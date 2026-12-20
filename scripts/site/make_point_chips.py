"""Image chips of a few Hasdeo reference points for the site's "Be the labeller" section.

Usage: python scripts/site/make_point_chips.py <Dec 2024-Jan 2025 composite> <Dec 2025-Jan 2026 composite>
The two files are the released composites the audit-2026-hasdeo change map was made from: hasdeo_large_t2_composite.tif
(release composites-v1, the run's before composite) and hasdeo_large_dj2026_composite.tif (release
audit-2026-hasdeo); both are checked by sha256 first. Run by hand, never in CI; it needs rasterio and Pillow.

Points: 6 decided points of the Hasdeo validation (reference/hasdeo_large_dj2025_dj2026_9b_draw1_*), drawn with a
fixed seed before any chip was made: 2 where both models map change (1a), 2 where only the U-Net does (1b), 1 stable
forest (2) and 1 possible loss (3); "decided" = the scored file has a loss / not-loss answer. Each chip is the 64 x 64
px window (640 m) whose pixel (32, 32) is the point's pixel, red / green / blue, reflectance 0-0.3 shown as 0-255
(the pre-registered chip stretch, docs/PREREGISTRATION.md 2026-12-09), no data black, nothing drawn on it. No model
is run and nothing is scored. Writes site/chips/: one PNG per point and season, chips.json and SHA256SUMS.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "reference" / "hasdeo_large_dj2025_dj2026_9b_draw1"
OUT = ROOT / "site" / "chips"
SEED = 20261221
DRAW = {"1a": 2, "1b": 2, "2": 1, "3": 1}  # points per stratum
SIZE, CENTRE = 64, 32  # chip side and the point's pixel inside it
STRETCH = 0.3  # reflectance shown as full brightness, as in the release chips
COMPOSITES = {  # season key -> (file name, sha256)
    "dj2025": ("hasdeo_large_t2_composite.tif", "0538d8a30a07c8d5fd46b69ee8d720c573f9cfeb84cb1778505975015d0d4a50"),
    "dj2026": (
        "hasdeo_large_dj2026_composite.tif",
        "14ab462880e7ffbfefcd46f2b50182b83094749991da368e74a6de0084e4c063",
    ),
}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def draw_points():
    """Point ids in the order they are shown: per stratum (sorted ids, seeded choice), then one seeded shuffle."""
    rng = np.random.default_rng(SEED)
    scored = read_csv(f"{REF}_scored.csv")
    chosen = []
    for stratum, n in DRAW.items():
        ids = sorted(int(r["point_id"]) for r in scored if r["stratum"] == stratum and r["ref"] != "")
        chosen += [int(i) for i in rng.choice(ids, size=n, replace=False)]
    return [int(i) for i in rng.permutation(chosen)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def chip(src, row, col):
    window = ((row - CENTRE, row - CENTRE + SIZE), (col - CENTRE, col - CENTRE + SIZE))
    bands = src.read([3, 2, 1], window=window).astype("float64")  # file order blue, green, red, ...: red first
    assert [src.descriptions[i - 1] for i in (3, 2, 1)] == ["red", "green", "blue"], src.descriptions
    img = np.nan_to_num(np.clip(bands / STRETCH, 0, 1), nan=0)
    return np.round(img * 255).astype("uint8").transpose(1, 2, 0)


def main(paths):
    files = dict(zip(COMPOSITES, map(Path, paths)))
    for season, (name, digest) in COMPOSITES.items():
        if files[season].name != name or sha256(files[season]) != digest:
            raise SystemExit(f"stop: {files[season]} is not the released {name}")
    key = {int(r["point_id"]): r for r in read_csv(f"{REF}_key.csv")}
    points = draw_points()
    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    for season, path in files.items():
        with rasterio.open(path) as src:
            for pid in points:
                row, col = int(key[pid]["row"]), int(key[pid]["col"])
                assert CENTRE <= row <= src.height - SIZE + CENTRE and CENTRE <= col <= src.width - SIZE + CENTRE
                name = f"point{pid:02d}_{season}.png"
                Image.fromarray(chip(src, row, col)).save(OUT / name, optimize=True)
                made.append(name)
    info = {
        "seed": SEED,
        "draw": DRAW,
        "points": points,
        "size_px": SIZE,
        "point_pixel": [CENTRE, CENTRE],
        "stretch": f"reflectance 0-{STRETCH} shown as 0-255",
        "composites": {s: {"file": n, "sha256": d} for s, (n, d) in COMPOSITES.items()},
    }
    (OUT / "chips.json").write_text(json.dumps(info, indent=1) + "\n", newline="\n")
    sums = [f"{sha256(OUT / n)}  {n}" for n in sorted(made + ["chips.json"])]
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_point_chips.py <dj2025 composite> <dj2026 composite>")
    main(sys.argv[1:])
