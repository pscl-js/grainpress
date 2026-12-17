"""Grainpress: direct anti-aliased rendering of a surface volume from CT.

CT arrays are [Z,Y,X]. Surface coordinates are XYZ. ROI (U,V) is the
first native pixel in a decimation block. Positive depth is dU cross dV.
No auto-orientation, ink prediction, frame registration or network calls.
"""

import argparse
import ctypes as ct
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
_D, _I, _P = ct.c_double, ct.c_int, ct.c_void_p


@lru_cache(maxsize=1)
def _library():
    path = HERE / "grainpress_kernel.so"
    fun = ct.CDLL(str(path)).render_gp
    fun.argtypes = [
        _P,
        _I,
        _I,
        _D,
        _D,
        _D,
        _D,
        _I,
        _I,
        _D,
        _P,
        _I,
        _P,
        _I,
        _P,
        _I,
        _I,
        _I,
        _D,
        _D,
        _D,
        _I,
        _P,
    ]
    fun.restype = None
    return fun


@dataclass
class Mesh:
    xyz: np.ndarray
    scale: tuple

    def __post_init__(self):
        self.xyz = np.ascontiguousarray(self.xyz, dtype=np.float32)
        if self.xyz.ndim != 3 or self.xyz.shape[-1] != 3 or min(self.xyz.shape[:2]) < 4:
            raise ValueError("Need H x W x 3 TIFXYZ vertices")
        if len(self.scale) != 2 or not all(np.isfinite(self.scale)) or min(self.scale) <= 0:
            raise ValueError("Expected two positive metadata scale factors")
        self.scale = tuple(map(float, self.scale))

    @classmethod
    def open(cls, path):
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        if meta.get("format", "tifxyz") != "tifxyz":
            raise ValueError("Expected TIFXYZ metadata")

        def load(key):
            with Image.open(path / (key + ".tif")) as img:
                a = np.array(img)
            if a.ndim != 2:
                raise ValueError(key + ": expected single-channel TIFF")
            return a

        xyz = np.stack([load(name) for name in "xyz"], axis=-1).astype(np.float32)
        # Exclude invalid and masked nodes, even when a tap lies on a knot.
        invalid = (~np.isfinite(xyz).all(axis=-1)) | (xyz[..., 2] <= 0) | (xyz < 0).any(axis=-1)
        if (path / "mask.tif").exists():
            mask = load("mask")
            if mask.dtype != np.uint8 or mask.shape != invalid.shape:
                raise ValueError("Expected a matching uint8 mask.tif")
            invalid |= mask != 255
        xyz[invalid, :] = np.nan
        return cls(xyz, meta["scale"])


def _volume(a):
    a = np.asarray(a)
    if a.ndim != 3 or a.dtype.kind != "u" or a.dtype.itemsize not in (1, 2):
        raise ValueError("Expected a uint8 or uint16 Z,Y,X CT volume")
    if min(a.shape) < 2 or max(a.shape) > 2**30:
        raise ValueError("Unsupported shape")
    return np.require(a, dtype=a.dtype.newbyteorder("="), requirements=["C", "ALIGNED"])


def stencil(factor, mode="press12"):
    if int(factor) != factor or not 1 <= factor <= 16:
        raise ValueError("factor must be an integer from 1 to 16")
    factor = int(factor)
    if mode == "point":
        return np.array([[0.0, 0.0, 1.0]])
    if mode.startswith("press"):
        try:
            entries = json.loads((HERE / "rules.json").read_text())[str(factor)][mode[5:]]
        except KeyError:
            raise ValueError("Use factors 2,3,4,5,6,8 and press5/12/16/25") from None
        return np.array(entries, dtype=float)
    if mode == "native":
        mode = "grid" + str(factor)
    if mode.startswith("grid"):
        n = int(mode[4:])
        if not 1 <= n <= 64:
            raise ValueError("grid size must be in 1..64")
        t = (np.arange(n) + 0.5) / n - 0.5
        return np.column_stack((np.tile(t, n), np.repeat(t, n), np.full(n * n, 1 / (n * n))))
    raise ValueError("Unknown stencil " + mode)


def _setup(mesh, uv, size, depth, factor, rule):
    if not isinstance(mesh, Mesh):
        raise TypeError("Expected a Mesh")
    w, h = map(int, size)
    if (w, h) != tuple(size) or min(w, h) < 1 or max(w, h) > 32768:
        raise ValueError("Bad output shape")
    if len(uv) != 2 or not np.isfinite(uv).all():
        raise ValueError("Bad origin")
    if not math.isfinite(factor) or factor <= 0 or factor > 64:
        raise ValueError("Bad spacing")
    depth = np.require(depth, dtype="=f8", requirements=["C", "ALIGNED"])
    if depth.ndim != 1 or not (0 < len(depth) <= 4096) or not np.isfinite(depth).all():
        raise ValueError("Bad layer offsets")
    if w * h * len(depth) > 64 * 1024**2:
        raise ValueError("Split this ROI into smaller windows")
    rule = np.require(rule, dtype="=f8", requirements=["C", "ALIGNED"])
    if (
        rule.ndim != 2
        or rule.shape[1] != 3
        or not (0 < len(rule) <= 65536)
        or not np.isfinite(rule).all()
        or (abs(rule[:, :2]) > 0.5).any()
        or min(rule[:, 2]) <= 0
        or abs(rule[:, 2].sum() - 1) > 1e-8
    ):
        raise ValueError("Bad quadrature rule")
    rule = rule.copy()
    rule[:, 2] /= rule[:, 2].sum()
    y, x, c = mesh.xyz.shape
    a = np.require(mesh.xyz, dtype="=f4", requirements=["C", "ALIGNED"])
    if c != 3 or len(mesh.scale) != 2 or max(y, x) > 2**30:
        raise ValueError("Invalid mesh")
    args = [
        a.ctypes.data,
        x,
        y,
        *mesh.scale,
        *uv,
        w,
        h,
        factor,
        rule.ctypes.data,
        len(rule),
        depth.ctypes.data,
        len(depth),
    ]
    return args, (a, rule, depth), (len(depth), h, w)


def project(mesh, block, xyz0, uv, size, depth, factor, rule):
    """Return float64 [D,H,W] on an in-memory uint8/uint16 block. Unavailable pixels are NaN."""
    args, keep, shape = _setup(mesh, uv, size, depth, factor, rule)
    block = _volume(block)
    if len(xyz0) != 3 or not np.isfinite(xyz0).all():
        raise ValueError("Bad XYZ origin")
    out = np.empty(shape, dtype=np.float64)
    _library()(
        *args, block.ctypes.data, *block.shape[::-1], *xyz0, block.itemsize, out.ctypes.data
    )
    return out


def bounds(mesh, uv, size, depth, factor, rule):
    """Exact half-open CT box (x,y,z) required by the chosen taps, or None."""
    args, keep, _ = _setup(mesh, uv, size, depth, factor, rule)
    box = np.empty((2, 3))
    _library()(*args, None, 0, 0, 0, 0, 0, 0, 0, box.ctypes.data)
    if not np.isfinite(box).all():
        return None
    if abs(box).max() > 2**30:
        raise ValueError("Coordinates out of range")
    return np.floor(box).astype(np.int64) + np.array([[0], [2]])


class RawZarr:
    """Local uncompressed Zarr V2. Missing chunks are never silently invented."""

    def __init__(self, path):
        self.path = Path(path)
        meta = json.loads((self.path / ".zarray").read_text())
        if (
            meta["zarr_format"] != 2
            or meta["order"] != "C"
            or meta.get("compressor")
            or meta.get("filters")
        ):
            raise ValueError("Install zarr and use --zarr-python for compressed or non-v2 data")
        self.shape = tuple(meta["shape"])
        self.chunk = tuple(meta["chunks"])
        self.sep = meta.get("dimension_separator", ".")
        self.dtype = np.dtype(meta["dtype"])
        if (
            len(self.shape) != 3
            or len(self.chunk) != 3
            or self.sep not in (".", "/")
            or self.dtype.kind != "u"
            or self.dtype.itemsize not in (1, 2)
            or not all(isinstance(v, int) and 1 <= v <= 2**30 for v in self.shape + self.chunk)
            or math.prod(self.chunk) * self.dtype.itemsize > 64 * 1024**2
        ):
            raise ValueError("Unsupported Zarr shape, chunk size, type or separator")
        # Cache a bounded set of the most recently visited chunks.
        cap = max(1, min(32, 64 * 1024**2 // (math.prod(self.chunk) * self.dtype.itemsize)))
        self.read = lru_cache(maxsize=cap)(self._read)

    def _read(self, key):
        path = self.path / self.sep.join(map(str, key))
        if path.stat().st_size != math.prod(self.chunk) * self.dtype.itemsize:
            raise OSError("Truncated or unexpected chunk: " + str(path))
        return np.fromfile(path, dtype=self.dtype).reshape(self.chunk)

    def __getitem__(self, slices):
        from itertools import product

        lo = np.array([s.start for s in slices])
        hi = np.array([s.stop for s in slices])
        out = np.empty(hi - lo, dtype=self.dtype)
        for key in product(
            *(range(a, b + 1) for a, b in zip(lo // self.chunk, (hi - 1) // self.chunk))
        ):
            start = np.array(key) * self.chunk
            end = start + self.chunk
            a = np.maximum(start, lo)
            b = np.minimum(end, hi)
            out[tuple(map(slice, a - lo, b - lo))] = self.read(key)[
                tuple(map(slice, a - start, b - start))
            ]
        return out


def _render_tile(mesh, source, uv, size, depth, factor, rule, out, max_bytes):
    limits = bounds(mesh, uv, size, depth, factor, rule)
    if limits is None:
        return
    lo, hi = limits[:, ::-1]
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, source.shape)
    if min(hi - lo) < 2:
        return
    if math.prod(map(int, hi - lo)) * np.dtype(source.dtype).itemsize > max_bytes:
        w, h = size
        if max(w, h) < 2:
            raise ValueError("One pixel covers too many chunks; inspect the mesh")
        axis = 0 if w >= h else 1
        for a, b in ((0, size[axis] // 2), (size[axis] // 2, size[axis])):
            region = list(size)
            region[axis] = b - a
            origin = list(uv)
            origin[axis] += factor * a
            area = [slice(None)] * 3
            area[2 - axis] = slice(a, b)
            _render_tile(
                mesh, source, origin, region, depth, factor, rule, out[tuple(area)], max_bytes
            )
        return
    block = np.asarray(source[tuple(map(slice, lo, hi))])
    out[:] = project(mesh, block, lo[::-1], uv, size, depth, factor, rule)


def render(mesh, source, uv, size, depth, factor=4, mode="press12", tile=32, max_bytes=48 << 20):
    """Stream tiles from any 3D source supporting dtype, shape and NumPy slicing."""
    w, h = map(int, size)
    if tile <= 0 or max_bytes <= 0:
        raise ValueError("Positive tile size and memory budget required")
    if (
        len(source.shape) != 3
        or np.dtype(source.dtype).kind != "u"
        or np.dtype(source.dtype).itemsize not in (1, 2)
    ):
        raise ValueError("Expected uint8 or uint16 3-D CT")
    rule = stencil(factor, mode)
    _, _, shape = _setup(mesh, uv, size, depth, factor, rule)
    out = np.full(shape, np.nan, dtype=np.float32)
    for j in range(0, h, tile):
        for i in range(0, w, tile):
            origin = (uv[0] + i * factor, uv[1] + j * factor)
            part = out[:, j : j + tile, i : i + tile]
            _render_tile(
                mesh, source, origin, part.shape[:0:-1], depth, factor, rule, part, max_bytes
            )
    return out


def _json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _new_array(path, name, shape, chunk, dtype, spacing, translation):
    root = path / name
    array = root / "0"
    array.mkdir(parents=True)
    _json(root / ".zgroup", {"zarr_format": 2})
    _json(
        root / ".zattrs",
        dict(
            multiscales=[
                {
                    "version": "0.4",
                    "name": name,
                    "axes": [dict(name=a, type="space", unit="micrometer") for a in "zyx"],
                    "datasets": [
                        dict(
                            path="0",
                            coordinateTransformations=[
                                dict(type="scale", scale=spacing),
                                dict(type="translation", translation=translation),
                            ],
                        )
                    ],
                }
            ]
        ),
    )
    _json(
        array / ".zarray",
        dict(
            zarr_format=2,
            shape=shape,
            chunks=chunk,
            dtype=np.dtype(dtype).str,
            order="C",
            filters=None,
            compressor=None,
            fill_value=0,
            dimension_separator=".",
        ),
    )
    return array


def render_zarr(
    mesh, src, path, uv, size, depth, voxel_um, factor=4, mode="press12", tile=32, chunk_side=128
):
    """Write two bounded-size, uncompressed OME-Zarr 0.4 groups; no full frame buffers."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if not math.isfinite(voxel_um) or voxel_um <= 0:
        raise ValueError("Need positive voxel pitch in micrometres")
    if not 1 <= len(depth) <= 4096:
        raise ValueError("Need 1 to 4096 layers")
    step = 1.0 if len(depth) == 1 else float(depth[1] - depth[0])
    if step <= 0 or not np.allclose(np.diff(depth), step, rtol=1e-8, atol=1e-9):
        raise ValueError("Use increasing uniformly spaced depths for Zarr")
    w, h = size
    if min(w, h) <= 0 or max(w, h) > 2**30 or not 1 <= chunk_side <= 256:
        raise ValueError("Unsupported output shape")
    stencil(factor, mode)
    pitch = [float(k * voxel_um) for k in (step, factor, factor)]
    first = [u + (factor - 1) / 2 for u in uv]
    start = [float(k * voxel_um) for k in [depth[0], first[1], first[0]]]
    shape = (len(depth), h, w)
    chunk = (min(len(depth), 8), min(h, chunk_side), min(w, chunk_side))
    if np.dtype(src.dtype).kind != "u" or np.dtype(src.dtype).itemsize not in (1, 2):
        raise ValueError("Need uint8 or uint16 CT")
    dtype = np.dtype(src.dtype).newbyteorder("<")
    path.mkdir(parents=True)
    marker = path / "INCOMPLETE"
    marker.write_text("Do not use this interrupted or still-running output.\n")
    _json(path / ".zgroup", dict(zarr_format=2))
    image = _new_array(path, "layers", shape, chunk, dtype, pitch, start)
    mask = _new_array(path, "valid", shape, chunk, np.uint8, pitch, start)
    supported = 0
    cd, ch, cw = chunk
    for y in range(0, h, ch):
        for x in range(0, w, cw):
            at = (uv[0] + x * factor, uv[1] + y * factor)
            width = min(w - x, cw)
            height = min(h - y, ch)
            # Process at most 32 depth layers per pass, never the whole stack.
            for z in range(0, len(depth), 32):
                vals = render(
                    mesh, src, at, (width, height), depth[z : z + 32], factor, mode, tile
                )
                for k in range(0, len(vals), cd):
                    a = vals[k : k + cd]
                    ok = np.isfinite(a)
                    if not ok.any():
                        continue
                    supported += int(ok.sum())
                    key = f"{(z + k) // cd}.{y // ch}.{x // cw}"
                    raw = np.zeros(chunk, dtype=dtype)
                    status = np.zeros(chunk, dtype=np.uint8)
                    raw[: len(a), :height, :width] = np.rint(np.where(ok, a, 0))
                    status[: len(a), :height, :width] = ok.astype(np.uint8) * 255
                    raw.tofile(image / key)
                    status.tofile(mask / key)
    if not supported:
        raise ValueError("No samples supported; inspect the CT frame and UV origin")
    result = dict(
        uv=uv,
        size=size,
        depth=list(depth),
        factor=factor,
        mode=mode,
        voxel_um=voxel_um,
        first_center=first,
        mesh_scale=mesh.scale,
        positive="normalized dU cross dV",
        valid_samples=supported,
        total_samples=math.prod(shape),
    )
    _json(path / "render.json", result)
    marker.unlink()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mesh", type=Path, help="TIFXYZ folder")
    p.add_argument("volume", type=Path, help="local level-0 Zarr array or 3-D .npy")
    p.add_argument("out", type=Path, help="new output directory")
    p.add_argument("--uv", nargs=2, type=int, required=True, metavar=("U", "V"))
    p.add_argument("--size", nargs=2, type=int, required=True, metavar=("WIDTH", "HEIGHT"))
    p.add_argument(
        "--depth", nargs="+", type=float, default=[0.0], help="signed CT-voxel offsets"
    )
    p.add_argument("--factor", type=int, default=4)
    p.add_argument("--mode", default="press12")
    p.add_argument("--tile", type=int, default=32)
    p.add_argument("--zarr-python", action="store_true", help="use installed zarr package")
    p.add_argument(
        "--zarr-out", action="store_true", help="stream separate OME-Zarr layers/valid arrays"
    )
    p.add_argument("--voxel-um", type=float, help="isotropic source voxel pitch in micrometres")
    opts = p.parse_args()
    if opts.out.exists():
        p.error("Output already exists")
    mesh = Mesh.open(opts.mesh)
    if opts.zarr_python:
        import zarr

        src = zarr.open_array(str(opts.volume), mode="r")
    elif opts.volume.suffix == ".npy":
        src = np.load(opts.volume, mmap_mode="r", allow_pickle=False)
    else:
        src = RawZarr(opts.volume)
    if opts.zarr_out:
        if opts.voxel_um is None:
            p.error("--zarr-out requires --voxel-um")
        r = render_zarr(
            mesh,
            src,
            opts.out,
            opts.uv,
            opts.size,
            opts.depth,
            opts.voxel_um,
            opts.factor,
            opts.mode,
            opts.tile,
        )
        print(
            f"{r['valid_samples']:,}/{r['total_samples']:,} supported samples, Zarr + validity mask"
        )
        return
    out = render(mesh, src, opts.uv, opts.size, opts.depth, opts.factor, opts.mode, opts.tile)
    valid = np.isfinite(out)
    if not valid.any():
        raise ValueError("No valid data here. Verify the CT frame and UV origin.")
    opts.out.mkdir(parents=True)
    (opts.out / "valid").mkdir()
    (opts.out / "layers").mkdir()
    for i, (layer, mask) in enumerate(zip(out, valid)):
        name = f"{i:03}.tif"
        Image.fromarray(
            np.rint(np.where(mask, layer, 0.0)).astype(np.dtype(src.dtype).newbyteorder("="))
        ).save(opts.out / "layers" / name)
        Image.fromarray(mask.astype(np.uint8) * 255).save(opts.out / "valid" / name)
    header = dict(
        uv=opts.uv,
        size=opts.size,
        factor=opts.factor,
        mode=opts.mode,
        depth=opts.depth,
        positive="normalized dU cross dV",
        mesh_scale=mesh.scale,
        valid_samples=int(valid.sum()),
        total_samples=valid.size,
        first_center=[x + (opts.factor - 1) / 2 for x in opts.uv],
    )
    (opts.out / "render.json").write_text(json.dumps(header, indent=2) + "\n")
    print(
        f"{valid.sum():,}/{valid.size:,} supported samples; unsupported texels masked explicitly"
    )


if __name__ == "__main__":
    main()
