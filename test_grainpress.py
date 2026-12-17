import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from grainpress import Mesh, RawZarr, bounds, project, render, render_zarr, stencil


def reference_frame(grid, u, v):
    """Independent use of the Catmull-Rom basis matrix, not the C++ implementation."""
    basis = np.array([[0, 2, 0, 0], [-1, 0, 1, 0], [2, -5, 4, -1], [-1, 3, -3, 1]]) / 2
    x = int(u)
    y = int(v)

    def weights(t):
        a = t - int(t)
        return np.array([[1, a, a * a, a**3], [0, 1, 2 * a, 3 * a * a]]) @ basis

    cols = weights(u)
    rows = weights(v)
    m = np.einsum("ba,dc,acj->bdj", rows, cols, grid[y - 1 : y + 3, x - 1 : x + 3])
    normal = np.cross(m[0, 1], m[1, 0])
    return m[0, 0], normal / np.linalg.norm(normal)


def scalar_oracle(mesh, vol, o, uv, wh, depth, factor, rule):
    out = np.zeros((len(depth), wh[1], wh[0]))
    for j in range(wh[1]):
        for i in range(wh[0]):
            for x, y, w in rule:
                u, v = (
                    np.array(uv) + (np.array([i + x, j + y]) + 0.5) * factor - 0.5
                ) * mesh.scale
                pt, n = reference_frame(mesh.xyz, u, v)
                coords = pt + np.asarray(depth)[:, None] * n - o
                out[:, j, i] += (w / rule[:, 2].sum()) * map_coordinates(
                    vol.astype(float),
                    coords[:, ::-1].T,
                    order=1,
                    mode="constant",
                    cval=np.nan,
                    prefilter=False,
                )
    return out


def dump_vol(path, arr, separator="/"):
    path.mkdir()
    chunk = (9, 8, 7)
    header = dict(
        shape=arr.shape,
        chunks=chunk,
        order="C",
        compressor=None,
        filters=None,
        dtype=arr.dtype.str,
        zarr_format=2,
        dimension_separator=separator,
        fill_value=0,
    )
    (path / ".zarray").write_text(json.dumps(header))
    for idx in np.ndindex(*np.ceil(np.array(arr.shape) / chunk).astype(int)):
        origin = np.multiply(chunk, idx)
        sub = arr[tuple(map(slice, origin, origin + chunk))]
        out = path / separator.join(map(str, idx))
        out.parent.mkdir(exist_ok=True, parents=True)
        pad = np.zeros(chunk, dtype=arr.dtype)
        pad[tuple(map(slice, sub.shape))] = sub
        pad.tofile(out)


def dump_mesh(path, mesh):
    path.mkdir()
    (path / "meta.json").write_text(json.dumps(dict(scale=mesh.scale, format="tifxyz")))
    for i, k in enumerate("xyz"):
        Image.fromarray(mesh.xyz[:, :, i]).save(path / f"{k}.tif")


class KernelTests(unittest.TestCase):
    def setUp(self):
        v, u = np.mgrid[:10, :12]
        self.plane = Mesh(np.stack([u * 4, v * 4, 15 + 0 * u], -1), (0.25, 0.25))
        self.curved = Mesh(
            np.stack(
                [u * 4 + v * 0.1, v * 4 + np.sin(u) + 2, 15 + 3 * np.sin(0.6 * u) + v * 0.35], -1
            ),
            (0.25, 0.25),
        )
        z, y, x = np.mgrid[:38, :41, :47]
        self.ramp = (100 * z + 2 * y + x).astype(np.uint16)
        self.noise = np.random.default_rng(73).integers(0, 256, size=x.shape, dtype=np.uint8)

    def test_exact_linear_field(self):
        for factor in (2, 3, 4, 5, 6, 8):
            for mode in ("point", "native", "press5", "press12", "press16", "press25"):
                got = project(
                    self.plane,
                    self.ramp,
                    [0] * 3,
                    (9, 10),
                    (2, 2),
                    [-2, 0, 3],
                    factor,
                    stencil(factor, mode),
                )
                d, v, u = np.meshgrid([-2, 0, 3], np.arange(2), np.arange(2), indexing="ij")
                want = (
                    100 * (15 + d)
                    + 2 * (10 + v * factor + (factor - 1) / 2)
                    + 9
                    + u * factor
                    + (factor - 1) / 2
                )
                np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_moments(self):
        for f in [2, 3, 4, 5, 6, 8]:
            for mode in ("press5", "press12", "press16", "press25"):
                x, y, w = stencil(f, mode).T
                self.assertTrue((w > 0).all())
                self.assertAlmostEqual(w.sum(), 1, places=8)
                maxdeg = 3 if mode == "press5" else 5
                for a in range(maxdeg + 1):
                    for b in range(maxdeg + 1 - a):
                        exact = 0 if a % 2 or b % 2 else 0.5 ** (a + b) / ((a + 1) * (b + 1))
                        self.assertAlmostEqual(w @ (x**a * y**b), exact, places=8)

    def test_oracle_on_non_axis_geometry(self):
        for shift, vol in [
            (np.zeros(3), self.noise),
            (np.array([1, 2, 3]), self.ramp.astype(">u2")),
        ]:
            args = (
                self.curved,
                vol,
                shift,
                (9, 11),
                (2, 2),
                (-1.25, 0, 2.5),
                4,
                stencil(4, "press12"),
            )
            np.testing.assert_allclose(project(*args), scalar_oracle(*args), atol=1e-9, rtol=0)

    def test_manual_surface_frame_translation(self):
        add = np.array([4096, 8192, 16384])
        high = Mesh(self.curved.xyz + add, self.curved.scale)
        args = (9, 11), (2, 2), (0.0, 1.0), 4, stencil(4)
        # At these coordinates float32 quantizes input knots. Compare with
        # exactly the same relative quantized knots at a small origin.
        low = Mesh(high.xyz - add, high.scale)
        np.testing.assert_allclose(
            project(high, self.noise, add, *args),
            project(low, self.noise, [0] * 3, *args),
            atol=1e-7,
            rtol=0,
        )

    def test_native_matches_full_render_then_mean(self):
        native = render(self.curved, self.noise, (8, 8), (5, 4), [-3, 0, 3], 4, "native")
        full = render(self.curved, self.noise, (8, 8), (20, 16), [-3, 0, 3], 1, "point")
        np.testing.assert_allclose(
            native, full.reshape(3, 4, 4, 5, 4).mean(axis=(2, 4)), rtol=1e-6
        )

    def test_chunked_and_streamed_match_with_budget_split(self):
        with TemporaryDirectory() as t:
            for sep, arr in [("/", self.noise), (".", self.ramp.astype(">u2"))]:
                root = Path(t) / str(arr.dtype.kind + str(arr.itemsize))
                dump_vol(root, arr, sep)
                args = (8, 8), (6, 5), [-4, 0, 5], 4
                want = project(self.curved, arr, [0] * 3, *args, stencil(4))
                got = render(self.curved, RawZarr(root), *args, tile=5, max_bytes=1800)
                np.testing.assert_allclose(got, want, rtol=1e-6)

    def test_degenerate_and_invalid_surfaces(self):
        broken = self.plane.xyz.copy()
        broken[..., 0] = 1
        for m in (Mesh(broken, (0.25, 0.25)), Mesh(np.full_like(broken, np.nan), (0.25, 0.25))):
            self.assertIsNone(bounds(m, (8, 8), (3, 3), [0], 4, stencil(4)))
            self.assertTrue(np.isnan(render(m, self.ramp, (8, 8), (3, 3), [0])).all())

    def test_partial_layer_and_edges(self):
        out = render(self.plane, self.ramp, (0, 0), (4, 4), [-19, 0, 22])
        self.assertTrue(np.isnan(out[[0, 2]]).all())
        # First two 4x4 blocks cross the one-knot cubic support margin.
        self.assertTrue(np.isnan(out[1, :2]).all())
        self.assertTrue(np.isnan(out[1, :, :2]).all())
        self.assertTrue(np.isfinite(out[1, 2:, 2:]).all())

    def test_file_mask(self):
        with TemporaryDirectory() as t:
            path = Path(t) / "mesh"
            dump_mesh(path, self.plane)
            a = np.full((10, 12), 255, dtype=np.uint8)
            a[3, 3] = 254
            Image.fromarray(a).save(path / "mask.tif")
            mesh = Mesh.open(path)
            self.assertTrue(np.isnan(mesh.xyz[3, 3]).all())
            self.assertTrue(np.isnan(render(mesh, self.noise, (12, 12), (1, 1), [0])).all())

    def test_controls(self):
        for factor in (0, 7, -1, 2.5):
            with self.assertRaises(ValueError):
                stencil(factor)
        for r in ([[0, 0, -1]], [[0.6, 0.6, 1]], [], [[0, 0, 0.3]], [[0, 0, np.nan]]):
            with self.assertRaises(ValueError):
                project(self.plane, self.noise, [0] * 3, (8, 8), (2, 2), [0], 4, r)
        with self.assertRaises(ValueError):
            render(self.plane, self.noise, (8, 8), (1, 1), [], 4)
        with self.assertRaises(ValueError):
            render(self.plane, self.ramp.astype(float), (8, 8), (1, 1), [0], 4)

    def test_missing_or_corrupt_chunks_not_silent(self):
        with TemporaryDirectory() as t:
            path = Path(t) / "v"
            dump_vol(path, self.noise)
            f = path / "0/0/0"
            f.write_bytes(b"x")
            src = RawZarr(path)
            with self.assertRaises(OSError):
                src[0:3, 0:3, 0:3]
            f.unlink()
            with self.assertRaises(FileNotFoundError):
                src[0:3, 0:3, 0:3]

    def test_zarr_output_matches_tiles(self):
        with TemporaryDirectory() as folder:
            base = Path(folder) / "out.zarr"
            origin = [8, 8]
            size = [5, 4]
            depth = np.linspace(-4, 4, 37).tolist()
            info = render_zarr(
                self.curved, self.ramp, base, origin, size, depth, 2.4, chunk_side=3
            )
            self.assertFalse((base / "INCOMPLETE").exists())
            self.assertEqual(info["valid_samples"], 5 * 4 * 37)
            want = np.rint(render(self.curved, self.ramp, origin, size, depth))
            got = RawZarr(base / "layers/0")[0:37, 0:4, 0:5]
            mask = RawZarr(base / "valid/0")[0:37, 0:4, 0:5]
            np.testing.assert_array_equal(got, want)
            self.assertTrue((mask == 255).all())
            meta = json.loads((base / "layers/.zattrs").read_text())["multiscales"][0]
            transforms = meta["datasets"][0]["coordinateTransformations"]
            np.testing.assert_allclose(transforms[0]["scale"], [2.4 * 8 / 36, 9.6, 9.6])
            np.testing.assert_allclose(transforms[1]["translation"], [-9.6, 22.8, 22.8])
            with self.assertRaises(FileExistsError):
                render_zarr(self.curved, self.ramp, base, origin, size, depth, 2.4)

    def test_zarr_invalid_pitch_and_offsets(self):
        with TemporaryDirectory() as folder:
            base = Path(folder) / "x"
            for values, pitch in [([-1, 1, 2], 1), ([1, 0, -1], 1), ([0], 0)]:
                with self.assertRaises(ValueError):
                    render_zarr(self.plane, self.noise, base, [12, 12], [2, 2], values, pitch)
                self.assertFalse(base.exists())

    def test_cli(self):
        with TemporaryDirectory() as t:
            path = Path(t)
            dump_mesh(path / "s", self.curved)
            np.save(path / "v.npy", self.noise)
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).with_name("grainpress.py")),
                str(path / "s"),
                str(path / "v.npy"),
                str(path / "out"),
                "--uv",
                "8",
                "8",
                "--size",
                "4",
                "4",
                "--depth",
                "-2",
                "0",
                "2",
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            with Image.open(path / "out/layers/001.tif") as img:
                got = np.array(img)
            want = render(self.curved, self.noise, (8, 8), (4, 4), [0])[0]
            np.testing.assert_array_equal(got, np.rint(want))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
