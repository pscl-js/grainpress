"""Small open-data excerpt for reproducing Grainpress measurements.
Only publicly served CT bytes, metadata and surface geometry; no ink/transcription data.
The originals belong to the Vesuvius Challenge; CC BY-NC 4.0, see README.
"""

import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SAMPLES = {
    "0500P2": (
        "PHerc0500P2/segments/20250628074500-500P2_front/mesh/20250628074500-on-20250526151718-2.215um-t2.tifxyz/",
        "PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr/0/",
    ),
    "0343P": (
        "PHerc0343P/segments/20250902170447--3_b2/mesh/20250902170447-on-20260304131111-2.215um-t2.tifxyz/",
        "PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/",
    ),
    "1667": (
        "PHerc1667/segments/20251220020000-w030_2025122002_flatboi/mesh/20251220020000-on-20251217075048-2.399um-t2.tifxyz/",
        "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/0/",
    ),
    "0139": (
        "PHerc0139/segments/20260206000000-w042_2026020613/mesh/20260206000000-on-20260102150214-2.399um.tifxyz/",
        "PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/0/",
    ),
    "0814": (
        "PHerc0814/segments/20250925212701-auto_grown_20250925212701145/mesh/20250925212701-on-20260309142202-2.399um-t2.tifxyz/",
        "PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr/0/",
    ),
}
ROOT = Path("input")


def fetch(item):
    name, rel = item
    if rel == "mesh/mask.tif":  # Absent on each of the five selected public meshes.
        if (ROOT / name / rel).exists():
            raise OSError("Unexpected local mask: " + rel)
        return (ROOT / name / rel).as_posix(), "absent"
    src = SAMPLES[name][int(rel.startswith("ct/"))] + rel.split("/", 1)[1]
    dest = ROOT / name / rel
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(BASE + src, timeout=40) as f:
                    data = f.read(24 * 1024**2 + 1)
                    if len(data) > 24 * 1024**2:
                        raise ValueError("Unexpectedly large file")
                    if f.getheader("Content-Length") and len(data) != int(
                        f.getheader("Content-Length")
                    ):
                        raise OSError("Partial download")
                break
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt == 2:
                    raise
            except OSError:
                if attempt == 2:
                    raise
            time.sleep(1.5 * (attempt + 1))
        with dest.open("xb") as f:
            f.write(data)
    return dest.as_posix(), hashlib.sha256(dest.read_bytes()).hexdigest()


# Digest over the sorted filename-to-SHA256 map. No CT input, coordinates or mesh
# are embedded. Validate geometry before opening it or selecting any CT chunks.
_DIGESTS = {
    False: (
        "dd7c06b9eaac54e8ddc22693932d654ff550fd34196ccad3efebfaced9ad85c5",
        "a5aca332a5cfaa3ad2a94bb80b20c7ca18267b5447d517fa1724cb0d9b8ba3df",
    ),
    True: (
        "b13edfd1581f375b373c680e38fd02de3d4f61728abc994dec03dcfb48227989",
        "d3396c8776d6e93fb4725955bdd055d8370e814d2efbeb4ff2c525cc5a44e587",
    ),
}


def retrieve(items, digest):
    requests = []
    for n, rel in items:
        if n not in SAMPLES or ".." in rel or "\\" in rel:
            raise ValueError(rel)
        if rel not in (
            "mesh/meta.json",
            "mesh/x.tif",
            "mesh/y.tif",
            "mesh/z.tif",
            "mesh/mask.tif",
            "ct/.zarray",
        ):
            parts = rel.split("/")
            if len(parts) != 4 or parts[0] != "ct" or not all(p.isdecimal() for p in parts[1:]):
                raise ValueError(rel)
        requests.append((n, rel))
    with ThreadPoolExecutor(max_workers=4) as pool:
        manifest = dict(pool.map(fetch, requests))
    real = {p: v for p, v in manifest.items() if v != "absent"}
    fingerprint = hashlib.sha256(json.dumps(real, sort_keys=True).encode()).hexdigest()
    if fingerprint != digest:
        raise ValueError(
            "Input fingerprint differs: source release, cache or selected region changed."
        )
    print(len(real), "public files validated against the aggregate fingerprint")
    return manifest


def metadata(names):
    return [
        (n, p)
        for n in names
        for p in (
            "mesh/meta.json",
            "mesh/x.tif",
            "mesh/y.tif",
            "mesh/z.tif",
            "mesh/mask.tif",
            "ct/.zarray",
        )
    ]


def chunks(sites):
    return sorted(
        {
            (a["sample"], "ct/%s/%s/%s" % (z // 128, y // 128, x // 128))
            for a in sites
            for x0, y0, z0 in [a["origin_xyz"]]
            for z in range(z0, z0 + a["size"], 128)
            for y in range(y0, y0 + a["size"], 128)
            for x in range(x0, x0 + a["size"], 128)
        }
    )


def prepare(full):
    from sites import select

    mesh_digest, ct_digest = _DIGESTS[full]
    names = ("1667", "0139", "0814", "0500P2", "0343P") if full else ("1667",)
    meshes = retrieve(metadata(names), mesh_digest)
    sites = [row for name in names for row in select(name)]
    if not full:
        sites = [a for a in sites if a["site"] == 0]
    blocks = retrieve(chunks(sites), ct_digest)
    if full:
        for fn, values in (
            ("mesh_checksums.json", meshes),
            ("chunk_checksums.json", blocks),
            ("sites.json", sites),
        ):
            Path(fn).write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")
        print("Wrote local check manifests and geometry selections for all five scans.")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--all",
        action="store_true",
        help="full five-scan reproduction (~228 MiB); otherwise only a 19 MiB display sample",
    )
    prepare(p.parse_args().all)
