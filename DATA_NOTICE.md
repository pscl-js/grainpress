# Source data and figure licenses

## Scope

The [MIT license](LICENSE) covers the original software and documentation:
the Python and C++ source, tests, Makefile, requirements, configuration,
mathematical quadrature coefficients in `rules.json`, and original prose.
It **does not** cover `examples.png`, `sampling.png`, their underlying
CT data or meshes, or grant any rights in third-party material.

The two research figures are distributed under
[Creative Commons Attribution–NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/).
Use of these figures or of the underlying data is separate from the
license to use the renderer itself. Keep the attribution and license,
identify any changes and do not use these materials commercially.
No endorsement by Vesuvius Challenge or the scan authors is implied.

## Attribution

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà,
Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson,
Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader,
C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of
Herculaneum Papyri*. Vesuvius Challenge, 2026.
[Dataset and license](https://github.com/ScrollPrize/open-data) ·
[Citation and format guide](https://scrollprize.org/data) ·
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

These are newer Vesuvius Challenge releases, not the pre-2025 DLS scans
in the EduceLab-Scrolls collection. The public object prefixes and
TIFXYZ transformations used are listed in [fixtures.py](fixtures.py):

| Papyrus | CT volume ID | Mesh ID | Sampling |
|---|---|---|---|
| PHerc1667 | 20251217075048 | 20251220020000 | 2.399 µm |
| PHerc0139 | 20260102150214 | 20260206000000 | 2.399 µm |
| PHerc0814 | 20260309142202 | 20250925212701 | 2.399 µm |
| PHerc0500P2 | 20250526151718 | 20250628074500 | 2.215 µm |
| PHerc0343P | 20260304131111 | 20250902170447 | 2.215 µm |

## Changes made for these figures

Derived visualizations by Grainpress contributors, 2026.

- [examples.png](examples.png): programmatically sampled surface crops,
  contrast scaling, numerical error maps and annotations. No text labels
  were inferred from the scrolls and no ink model was applied.
- [sampling.png](sampling.png): sampling stencils and a chart summarizing
  numerical integration error on the five scans. It is a diagram of the
  experiment, not a map of writing or a reading.

The README reports aggregate measurements; it does not relicense
source data. Raw CT chunks, mesh files, per-site tables, checksum
manifests, local caches and compiled artifacts are not distributed.
Optional reproduction scripts fetch the originals from the public
dataset and derive those research outputs locally. Respect the
upstream data license when using downloaded or regenerated material.

## Dependencies

No third-party library source code or binaries are bundled. Use your own
Python and C++ toolchains. The reproducible Python environment references
[NumPy](https://numpy.org/doc/stable/license.html) and
[SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) (BSD),
[Pillow](https://pillow.readthedocs.io/en/stable/about.html#license) (MIT-CMU)
and [Matplotlib](https://matplotlib.org/stable/project/license.html)
(Matplotlib license). Optional zarr-python support uses an independently
installed copy; it is not needed for the included benchmark. Each package
retains its own terms.
