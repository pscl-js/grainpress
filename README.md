# Grainpress

A CPU renderer for making small, depth-preserving previews from a papyrus surface mesh and its registered CT volume.

**What problem does it solve?** A 2.399 µm scan sampled every fourth pixel is convenient to browse at about 9.6 µm. Sampling once per output pixel can alias fine texture. Rendering 16 full-resolution samples and averaging them is more accurate, but expensive. Reducing the CT volume in all three dimensions also changes the depth response. Grainpress instead filters *in the coordinates of the curved sheet*. It estimates area without averaging separate depth layers or writing a full-resolution intermediate.

**What it does not do.** It does not detect ink, correct a bad mesh, decode writing or predict readability. Its reference is a dense numerical integral of the same CT reconstruction, not a scan at infinite resolution. The test compares sampling algorithms inside this implementation, **not** a claim about a timing or bug in an upstream application.

![Sampling positions, sample counts and measured integration error](sampling.png)

*Research figure: Grainpress contributors, based on [Vesuvius Challenge CT data](https://github.com/ScrollPrize/open-data). [Credits and changes](DATA_NOTICE.md) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).*

## Reproduce a real render in a few minutes

Tested on x86-64 Linux with GCC 14, GNU make and CPython 3.12. The C++17 kernel needs no external C++ library. Python uses NumPy and Pillow; SciPy is for tests, site selection and optional filter design. Matplotlib is only needed for plots. Exact tested versions are in `requirements.txt`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
make
make test
python3 fixtures.py
python3 grainpress.py input/1667/mesh input/1667/ct preview \
  --uv 8740 22524 --size 48 48 --factor 4 --depth -6 -3 0 3 6
```

The fixture command is the only download in the research scripts. By default it gets one public, roughly 19 MiB excerpt from PHerc1667. It checks the geometry and eight unsigned, uncompressed 128³ level-0 chunks against aggregate SHA-256 fingerprints. These files remain local and are subject to the [source data license](DATA_NOTICE.md). The example writes five grayscale TIFFs under `preview/layers/` and separate masks under `preview/valid/`. Unsupported pixels are zero **only** on disk; consult the validity mask (255 valid, 0 unavailable). In memory they are NaN. Existing output directories are never overwritten.

For large regions, use the streamed Zarr writer. It writes two separate single-resolution OME-Zarr 0.4 image groups, `layers/` and `valid/`, each with an uncompressed level 0, plus a render description. The coordinate transforms describe the **flattened** frame, not the original 3D scan frame.

```sh
python3 grainpress.py input/1667/mesh input/1667/ct preview.zarr \
  --uv 8740 22524 --size 48 48 --depth -6 -3 0 3 6 \
  --factor 4 --zarr-out --voxel-um 2.399
```

Use a full local CT array for other regions. The fixture deliberately omits all other chunks. A missing source chunk raises an error in the raw reader, not a silent sheet of black. Do not use an output with an `INCOMPLETE` marker. The TIFF path buffers one small result; for large work the Zarr path splits both spatial and depth dimensions. It holds the mesh, the CT chunk cache and bounded work tiles, not the entire rendered Z stack. The memory budget is for a CT block, not an absolute cap on process RSS. There is no network access inside the renderer.

## Integration and coordinates

- Mesh: matching `x.tif`, `y.tif`, `z.tif` arrays of XYZ coordinates and `meta.json` with two positive scale values (mesh knots per full-resolution pixel). A present uint8 `mask.tif` must equal 255. Nonfinite vertices, negative coordinates and Z ≤ 0 are invalid. No extrapolation beyond complete four-by-four knot support. This intentionally masks some boundaries rather than guessing.
- Volume: local **level array**, not its parent group, in Z,Y,X order. Supply a C-order uncompressed Zarr v2 directory with standard, padded chunks, or an unsigned 8- or 16-bit `.npy` array. For other encodings, an optional `--zarr-python` adapter calls installed zarr-python; that adapter is not part of the measured path and honors the library's fill rules.
- The user supplies an already registered isotropic CT and mesh in the same coordinate frame. No transforms or orientation are inferred. Increasing signed depth follows the normalized cross product of surface derivatives dU × dV. Check the sheet orientation before assigning physical meaning.
- `--uv U V` selects the first native pixel centre in the first block. With factor F, output (i,j) is centred at (U+iF+(F−1)/2, V+jF+(F−1)/2). `--size` is output **width height**. Depth offsets are in input voxels. Zarr requires increasing, evenly spaced offsets. A single-depth Zarr uses one voxel as its nominal spacing.
- Use `--mode point` for a centre sample, `--mode native` for the complete F × F discrete mean, or `--mode grid32` for the expensive numerical reference. **press12** is the default. Other `press` stencils (5, 16 and 25) are experiments. Weights exist for factors 2, 3, 4, 5, 6 and 8. The quantitative claim below is **only** for factor 4. The 16-tap variant did not improve over 12 in this test.
- Python callers can use `Mesh.open(path)` and `render(mesh, array, (u,v), (w,h), depth, factor=4)` with a sliceable CT source. `project` accepts a resident block plus its global XYZ origin and a quadrature rule. Neither function sends or publishes anything.

## Does this help on actual surfaces?

The held-out inputs were chosen by mesh geometry before loading their CT intensities. There are 12 small scored windows per scan, split between low and high tilt at six locations along the sheet. Each window contributes 16 × 16 pixels at 5 signed depths. The 48 × 48 illustrations are additional, excluded windows. The two flat zero windows were retained, not filtered out. Each comparison uses the same supported pixel/depth mask and the same bicubic sheet, trilinear CT and aligned footprint. See [experiment split](PROTOCOL.md) and the instructions below for reproducing per-site evidence and coordinates.

| Scan | Role | Centre | 16 native | 12 Grainpress |
|:--|:--|--:|--:|--:|
| PHerc1667 | development | 3.5416 | 0.1692 | 0.1039 |
| PHerc0139 | development | 2.3904 | 0.1175 | 0.0582 |
| PHerc0814 | development | 3.3508 | 0.1675 | 0.1131 |
| PHerc0500P2 | confirmation | 1.9075 | 0.0974 | 0.0572 |
| PHerc0343P | confirmation | 2.1077 | 0.0983 | 0.0647 |
| **Combined confirmation** | **30,720 samples** | **2.0101** | **0.0979** | **0.0611** |
| **All scored windows** | **76,800 samples** | **2.7410** | **0.1339** | **0.0830** |

Values are root mean squared error in original 8-bit intensity units versus 32 × 32 per-pixel midpoint integration. The reference's own difference from a 64 × 64 grid is 0.0014. Press12 reduced RMSE by **38.0%** versus the native 16 samples and **37.6%** on the two reserved scans. It beat the native mean on 56/60 scored windows, including all 24 confirmation windows, lost on two and tied on two. After quantization, the share of values disagreeing with the rounded reference fell from 8.56% to 5.38%. Errors here are often below one grayscale step, not a dramatic change in visual contrast. Additional baselines and timings are in the evidence file: the 16-point Gauss-Legendre rule returned 0.1180 RMSE; 25-tap Grainpress achieved 0.0392 at greater cost.

![Five real CT crops and magnified absolute errors; see scale labels](examples.png)

*Research figure: Grainpress contributors, based on [Vesuvius Challenge CT data](https://github.com/ScrollPrize/open-data). [Credits and changes](DATA_NOTICE.md) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).*

Do not compare darkness across different error scales. The **last two columns** alone share the same 0 to 0.4 gray-level scale. The first residual column is 0 to 8. These are tiny local texture patches, not text readings.

### Run the full comparison

```sh
export OPENBLAS_NUM_THREADS=1
python3 fixtures.py --all
python3 sites.py
python3 compare.py
python3 figures.py
```

About 228 MiB total open CT and geometry. SHA-256 checks stop if a public object changes. The full fixture command selects sites before reading CT intensities and generates `sites.json`, `mesh_checksums.json` and `chunk_checksums.json`. The comparison writes all per-window results to `measurements.json`. The plotting command writes both images under `reproduced/`, leaving the published versions untouched. CPU timing quantiles are wall time for the resident kernel, 24 passes per method after warm-up, rotating order, not disk throughput or the whole application. In the reference run, median native-mean time divided by median Press12 time ranged from 1.12× to 1.21× across the five display patches. The 12-tap scheme is more work than point sampling. The 25% reduction in taps is relative to a 16-tap **native mean** only. A 4×4 full-plane intermediate, if written, has 16 times as many pixels as this preview; a streaming implementation of the native mean can also avoid that intermediate.

## Where do the 12 samples come from?

On a normalized square [−1,1]² place four points on the coordinate axes and eight points related by axis exchange and reflection. Fit positive weights and radii to integrate the constant, x², x⁴ and x²y² moments (1, 1/3, 1/5, 1/9). By symmetry this integrates all polynomials up to total degree five. The real CT integrand is piecewise, so polynomial exactness is not enough. A random subvoxel phase of a trilinearly interpolated white lattice has separable cubic B-spline covariance, the autocorrelation of its tent interpolation kernel. Average the covariance over sheet orientations, then minimize expected squared integration error subject to the moment constraints. This is a design prior, **not a claim that CT noise is white**.

`design.py` uses no scroll data. It regenerates `rules.json` with NumPy and SciPy. A different optimization stack may change low-order digits, so the frozen rules are shipped. We compared several model families on the three development scans before fixing the 12-tap choice. In the renderer, each tap evaluates the Catmull-Rom surface and its local normal afresh; the depth coordinate never enters the averaging kernel.

### Limits and provenance

The five scans cover small, locally regular regions; this is not an exhaustive scroll evaluation. Dense reference quadrature checks numerical sampling only. It cannot compensate for inaccurate surface traces, physical blur, or a wrong scan transform. A downstream experiment on labeled passages would be needed before claiming improved detection.

## License and authorship

The [MIT license](LICENSE) covers the original code, mathematical weights and written documentation. The two research figures and their underlying Vesuvius Challenge materials are separate and remain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [data sources, full attribution, modifications and license boundaries](DATA_NOTICE.md). No raw CT scans or surface meshes are included.

An OpenAI coding agent contributed substantially to the method, implementation, experiment design, testing and numerical analysis. This independent renderer is not an official Vesuvius Challenge release or an upstream pull request.
