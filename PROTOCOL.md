# Experiment split

Grainpress is a deterministic CPU renderer, not an ink detector or a learned model.
Atlas sites are selected from geometry only (`sites.py`). Each scroll has one 48 by 48 display patch and
12 16 by 16 patches from less tilted and more tilted parts of the mesh in six equal-population bands.
The display patch does not count toward the primary metric.

- Initial iterations: PHerc1667, PHerc0139, PHerc0814 at 2.399 micrometre scan resolution.
- Confirmation set (reserved before loading CT): PHerc0500P2 and PHerc0343P at 2.215 micrometres.
  Choose the published transformed mesh with largest original minimum reported grid dimension per
  volume; choose the latest available transform (`-t2`).
- Primary test: scale 1/4, 4 by 4 native-voxel footprint, signed normal offsets [-6,-3,0,3,6],
  compare the 12-tap correlated, moment-constrained rule with center point, 3x3 and 4x4 midpoint means
  and conventional Gauss-Legendre, on the common supported subset. Reference is a dense 32x32
  midpoint integral of a trilinearly reconstructed CT signal on a bicubic sheet. Report a denser 64x64
  convergence check. Compute RMSE in native CT intensity units. No selective rejection of flat regions.
- Claim area integration, not ink accuracy, novel lettering or readability. Publish no raw volume or mesh.
