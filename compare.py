"""Reproduce Grainpress measurements. Offline, no model or code downloads."""

import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from fixtures import ROOT, SAMPLES, chunks, metadata, _DIGESTS
from grainpress import Mesh, RawZarr, project, stencil

HOLDOUT = ("0500P2", "0343P")
DEPTH = (-6.0, -3.0, 0.0, 3.0, 6.0)
FACTOR = 4


def gauss(n):
    q, w = np.polynomial.legendre.leggauss(n)
    return np.column_stack((np.tile(q, n) / 2, np.repeat(q, n) / 2, np.outer(w, w).ravel() / 4))


def get_rules():
    rules = {
        m: stencil(FACTOR, m)
        for m in (
            "point",
            "grid2",
            "grid3",
            "native",
            "press5",
            "press12",
            "press16",
            "press25",
            "grid64",
        )
    }
    rules.update({f"gauss{n}": gauss(n) for n in (2, 3, 4)})
    return rules


def readblock(src, a):
    o = np.array(a["origin_xyz"][::-1])
    return src[tuple(map(slice, o, o + a["size"]))]


def check_manifests(sites):
    groups = (
        ("mesh_checksums.json", metadata(SAMPLES)),
        ("chunk_checksums.json", chunks(sites)),
    )
    for (filename, items), digest in zip(groups, _DIGESTS[True]):
        recorded = json.loads(Path(filename).read_text())
        real = {p: v for p, v in recorded.items() if v != "absent"}
        if hashlib.sha256(json.dumps(real, sort_keys=True).encode()).hexdigest() != digest:
            raise ValueError(f"Unrecognized inputs in {filename}; run fixtures.py --all")
        if set(recorded) != {(ROOT / sample / rel).as_posix() for sample, rel in items}:
            raise ValueError(f"Unexpected file list in {filename}")
        for name, hexsum in recorded.items():
            if hexsum == "absent":
                if Path(name).exists():
                    raise ValueError(f"{name} was originally absent")
            elif hashlib.sha256(Path(name).read_bytes()).hexdigest() != hexsum:
                raise ValueError("Changed input: " + name)


def compare_site(mesh, src, a, rules):
    block = readblock(src, a)
    shape = (a["width"],) * 2
    args = mesh, block, a["origin_xyz"], a["origin_uv"], shape, DEPTH, FACTOR
    ref = project(*args, stencil(FACTOR, "grid32"))
    outs = {name: project(*args, rule) for name, rule in rules.items()}
    mask = np.isfinite(ref)
    for arr in outs.values():
        mask &= np.isfinite(arr)
    total = ref.size
    n = int(mask.sum())
    if not n:
        raise ValueError("No overlap at " + str(a))
    masks = {name: int(np.isfinite(arr).sum()) for name, arr in outs.items()}
    err = {name: (arr[mask] - ref[mask]) for name, arr in outs.items()}
    sse = {name: float(v @ v) for name, v in err.items()}
    rounded = {
        name: int((np.rint(arr[mask]) != np.rint(ref[mask])).sum()) for name, arr in outs.items()
    }
    row = dict(
        rounded_changed=rounded,
        sample=a["sample"],
        site=a["site"],
        label=a["label"],
        n=n,
        total=total,
        mask_count=masks,
        min=float(np.min(ref[mask])),
        max=float(np.max(ref[mask])),
        sse=sse,
        against64={
            name: float(np.sum((v - err["grid64"]) ** 2))
            for name, v in err.items()
            if name != "grid64"
        },
    )
    return row


def aggregate(rows):
    count = sum(r["n"] for r in rows)

    def table(k):
        return {name: (sum(r[k][name] for r in rows) / count) ** 0.5 for name in rows[0][k]}

    main = table("sse")
    secondary = table("against64")
    rounded = {
        n: sum(r["rounded_changed"][n] for r in rows) / count for n in rows[0]["rounded_changed"]
    }
    return dict(
        fraction_different_after_rounding=rounded,
        windows=len(rows),
        samples=count,
        possible=sum(r["total"] for r in rows),
        rmse=main,
        rmse_vs64=secondary,
        lower_than_native=sum(r["sse"]["press12"] < r["sse"]["native"] for r in rows),
        tied_native=sum(abs(r["sse"]["press12"] - r["sse"]["native"]) < 1e-15 for r in rows),
        constant_zero=sum(r["min"] == 0 == r["max"] for r in rows),
        pct_lower_than_native=100 * (1 - main["press12"] / main["native"])
        if main["native"]
        else None,
        pct_lower_than_point=100 * (1 - main["press12"] / main["point"])
        if main["point"]
        else None,
    )


def speed(mesh, src, a):
    """Warm in-memory exact same ROI and offsets. No I/O, repeated in rotating order."""
    block = readblock(src, a)
    size = (a["width"],) * 2
    args = mesh, block, a["origin_xyz"], a["origin_uv"], size, DEPTH, FACTOR
    modes = ("press12", "native", "grid3", "point")
    taps = {k: stencil(4, k) for k in modes}
    detail = {k: [] for k in modes}
    for name in modes:
        project(*args, taps[name])
    for i in range(24):
        j = i % len(modes)
        for k in modes[j:] + modes[:j]:
            t = perf_counter()
            project(*args, taps[k])
            detail[k].append(1000 * (perf_counter() - t))
    return {
        k: {
            q: float(np.percentile(times, v))
            for q, v in (("q25", 25), ("median", 50), ("q75", 75))
        }
        for k, times in detail.items()
    }


def evaluate():
    sites = json.loads(Path("sites.json").read_text())
    check_manifests(sites)
    names = list(dict.fromkeys(s["sample"] for s in sites))
    rules = get_rules()
    rows = []
    speeds = {}
    report = {}
    for name in names:
        src = RawZarr(ROOT / name / "ct")
        mesh = Mesh.open(ROOT / name / "mesh")
        subset = [s for s in sites if s["sample"] == name]
        for a in subset:
            rows.append(compare_site(mesh, src, a, rules))
        speeds[name] = speed(mesh, src, subset[0])
        base = [r for r in rows if r["sample"] == name and r["site"]]
        report[name] = aggregate(base)
        print(
            name,
            "RMSE point, native, press12, ref32-to-64",
            *(
                round(report[name]["rmse"][k], 4)
                for k in ("point", "native", "press12", "grid64")
            ),
            flush=True,
        )
    for tag, include in [
        ("all", lambda r: True),
        ("development", lambda r: r["sample"] not in HOLDOUT),
        ("confirmation", lambda r: r["sample"] in HOLDOUT),
        ("low_tilt", lambda r: r["label"] == "low-tilt"),
        ("high_tilt", lambda r: r["label"] == "high-tilt"),
    ]:
        report[tag] = aggregate([r for r in rows if r["site"] and include(r)])
    report["display_only"] = aggregate([r for r in rows if not r["site"]])
    hashes = {
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in (
            "kernel.cpp",
            "grainpress.py",
            "PROTOCOL.md",
            "rules.json",
            "sites.json",
            "mesh_checksums.json",
            "chunk_checksums.json",
            "compare.py",
            "fixtures.py",
            "sites.py",
        )
    }
    return dict(
        reference="grid32",
        factor=FACTOR,
        offsets=DEPTH,
        confirmation_samples=HOLDOUT,
        source_digests=hashes,
        taps={k: len(v) for k, v in rules.items()},
        runtime=dict(
            platform=platform.machine(), python=platform.python_version(), numpy=np.__version__
        ),
        summaries=report,
        display_kernel_ms=speeds,
        per_site=rows,
    )


if __name__ == "__main__":
    result = evaluate()
    Path("measurements.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    for t in ("all", "confirmation"):
        s = result["summaries"][t]
        print(
            t,
            s["samples"],
            "/",
            s["possible"],
            "press12 RMSE reduction vs native",
            round(s["pct_lower_than_native"], 2),
            "%",
        )
