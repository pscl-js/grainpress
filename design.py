"""Design surface-plane CT quadrature without training on any CT images.

A trilinearly interpolated *white* lattice, shifted by a random subvoxel
phase, has separable cubic B-spline covariance (autocorrelation of a tent).
Average that covariance over all sheet orientations. Then minimize the
expected squared error of a cubature rule for a unit square stretched by
the desired downsampling factor. No scroll, ink, or competition data are
used to select the weights, locations or number of taps.
"""

import json

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def kernel():
    def b(x):
        return np.where(x < 1, (4 - 6 * x * x + 3 * x * x * x) / 6, np.maximum(2 - x, 0) ** 3 / 6)

    # Positive octant only, with uniform height and azimuth.
    z, w = leggauss(32)
    phi = (z + 1) * (np.pi / 4)
    z = (1 + z) / 2
    h = np.sqrt(1 - z * z)[:, None]
    angles = np.stack(np.broadcast_arrays(h * np.cos(phi), h * np.sin(phi), z[:, None]), axis=-1)
    grid = np.linspace(0, 3.5, 1401)
    cov = []
    for r in np.array_split(grid, 50):
        product = b(r[:, None, None, None] * angles).prod(axis=-1)
        cov.extend(((product @ w) @ w) / 4)
    curve = CubicSpline(grid, cov, bc_type=((1, 0.0), (1, 0.0)))
    return lambda x: curve(np.minimum(x, 3.5))


def orbit(pattern, theta):
    points = []
    weights = []
    pos = 0
    for name in pattern:
        if name == "o":
            a = b = 0.0
        else:
            a = theta[pos]
            pos += 1
            if name == "d":
                b = a
            elif name == "g":
                b = theta[pos]
                pos += 1
            else:
                b = 0.0
        group = sorted(
            {(x * s, y * t) for x, y in ((a, b), (b, a)) for s in (1, -1) for t in (1, -1)}
        )
        points.extend(group)
        weights.extend([theta[pos] / len(group)] * len(group))
        pos += 1
    return np.array(points), np.array(weights)


def optimize(kernel, factor, pattern, theta, moments):
    # Integrate against the continuous target and compare quadrature rules.
    x, w = leggauss(max(32, 8 * factor))
    target = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
    t_w = np.outer(w, w).ravel() / 4

    def risk(theta):
        pts, weights = orbit(pattern, theta)
        return (
            weights @ kernel(cdist(pts, pts) * (factor / 2)) @ weights
            - 2 * weights @ kernel(cdist(pts, target) * (factor / 2)) @ t_w
        )

    bounds = [(0.001, 0.999)] * len(theta)

    def constraints(t):
        p, w = orbit(pattern, t)
        x2, y2 = (p * p).T
        # Reflection and axis-swap symmetry enforce all odd moments,
        # equal even moments for each axis, and no odd cross terms.
        return np.array(
            [w.sum() - 1, w @ x2 - 1 / 3, w @ (x2 * x2) - 1 / 5, w @ (x2 * y2) - 1 / 9]
        )[:moments]

    opt = minimize(
        risk,
        theta,
        method="SLSQP",
        bounds=bounds,
        constraints=[dict(type="eq", fun=constraints)],
        options=dict(maxiter=350, ftol=2e-12),
    )
    if max(abs(constraints(opt.x))) > 1e-8:
        raise ArithmeticError("moment mismatch")
    if not opt.success:
        raise ArithmeticError(opt.message)
    pos, wt = orbit(pattern, opt.x)
    return np.column_stack((pos / 2, wt)).round(12).tolist()


def design():
    k = kernel()
    families = [
        ("od", [0.20, 0.64, 0.8], 2),
        ("ag", [0.43, 0.36, 0.4, 0.79, 0.64], 4),
        ("ddg", [0.23, 0.25, 0.76, 0.25, 0.73, 0.23, 0.5], 4),
        ("oadadg", [0.04, 0.39, 0.16, 0.39, 0.16, 0.79, 0.16, 0.79, 0.16, 0.79, 0.39, 0.32], 4),
    ]
    out = {}
    for f in [2, 3, 4, 5, 6, 8]:
        rules = [optimize(k, f, *cfg) for cfg in families]
        out[str(f)] = {str(len(t)): t for t in rules}
    return out


if __name__ == "__main__":
    print(json.dumps(design(), indent=1, sort_keys=True))
