"""Select samples by geometry only, before any CT bytes are opened.
Two held-out orientation strata plus a larger display site, per scroll.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from fixtures import ROOT, chunks


def select(name):
    base = ROOT / name / "mesh"
    meta = json.loads((base / "meta.json").read_text())
    scale = np.asarray(meta["scale"])
    xyz = np.stack([np.asarray(Image.open(base / (axis + ".tif"))) for axis in "xyz"], -1)
    mask = (xyz[..., 2] > 0) & np.all(np.isfinite(xyz), axis=2)
    if (base / "mask.tif").is_file():
        mask &= np.asarray(Image.open(base / "mask.tif")) == 255
    # Select interior, locally regular geometry (avoid tiny, degenerate or masked stubs).
    y, x = np.where(binary_erosion(mask, iterations=int(3 + 72 * max(scale))))
    dx = (xyz[y, x + 1] - xyz[y, x - 1]) * (0.5 * scale[0])
    dy = (xyz[y + 1, x] - xyz[y - 1, x]) * (0.5 * scale[1])
    lens = np.column_stack((np.linalg.norm(dx, axis=-1), np.linalg.norm(dy, axis=-1)))
    regular = (
        (lens.min(axis=1) > 0.90) & (lens.max(axis=1) < 1.1) & (abs((dx * dy).sum(axis=1)) < 0.10)
    )
    normal = np.cross(dx, dy)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    tilt = 1 - np.max(abs(normal), axis=1)
    p = xyz[y, x]
    vox = np.array(json.loads((ROOT / name / "ct/.zarray").read_text())["shape"])[::-1]
    anchors = []
    # Large center page chip: nearest interior vertex to the centre of a block of eight chunks.
    # 12 other patches: closest vertex for each orientation x vertical slab in the surface.
    for k in range(13):
        wide = k == 0
        corner = (np.floor(p / 128 + (0.5 if wide else 0.0)).astype(int) - int(wide)) * 128
        stride = 256 if wide else 128
        good = regular & ((corner >= 0) & (corner + stride <= vox)).all(axis=1)
        if not wide:
            q = (k - 1) // 2
            t = np.percentile(tilt, [35, 65])
            good &= (tilt < t[0]) if k % 2 else (tilt >= t[1])
            low, high = np.percentile(y, [q * 100 / 6, (q + 1) * 100 / 6])
            good &= (y >= low) & (y <= high)
        for a in anchors:
            good &= np.max(np.abs(p - a["center_xyz"]), axis=1) > 260
        distance = abs(p - corner - stride / 2).max(axis=1)
        if not good.any():
            raise ValueError((name, k, "No eligible vertices"))
        i = int(np.argmin(np.where(good, distance, np.inf)))
        # align to the full grid's 4x4 blocks
        width = 48 if wide else 16
        origin = (np.rint(np.array([x[i], y[i]]) / (scale * 4)).astype(int) - width // 2) * 4
        anchors.append(
            dict(
                sample=name,
                site=k,
                width=width,
                origin_uv=origin.tolist(),
                center_xyz=p[i].round().astype(int).tolist(),
                label="display" if wide else ("low-tilt" if k % 2 else "high-tilt"),
                tilt=float(tilt[i]),
                origin_xyz=corner[i].tolist(),
                size=stride,
            )
        )
    return anchors


if __name__ == "__main__":
    actual = [x for n in ("1667", "0139", "0814", "0500P2", "0343P") for x in select(n)]
    source = json.loads(Path("sites.json").read_text())
    # Only the explanatory tilt metric may have platform-specific roundoff.
    for sites in (actual, source):
        for row in sites:
            row.pop("tilt")
    if actual != source:
        raise ValueError("Selected sites differ from the frozen geometry-only benchmark")
    print(len(actual), "windows;", len(chunks(actual)), "chunks. Geometry selection agrees.")
