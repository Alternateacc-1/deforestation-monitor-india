"""Image chips of the 80 Hasdeo reference points for the site's "Check it yourself" section.

Usage: python scripts/site/make_point_chips.py <Dec 2024-Jan 2025 composite> <Dec 2025-Jan 2026 composite>
The two files are the released composites the audit-2026-hasdeo change map was made from: hasdeo_large_t2_composite.tif
(release composites-v1, the run's before composite) and hasdeo_large_dj2026_composite.tif (release
audit-2026-hasdeo); both are checked by sha256 first. Run by hand, never in CI; it needs rasterio and Pillow.

Points: all 80 points of the Hasdeo validation (reference/hasdeo_large_dj2025_dj2026_9b_draw1_key.csv), so none is
picked. Each chip is a 128 x 128 px window (1.28 km) with the point's pixel at (64, 64); near the edge of the grid the
window moves inside it, and chips.json holds where the point's pixel then is. Red / green / blue, reflectance 0-0.3
shown as 0-255 (the pre-registered chip stretch, docs/PREREGISTRATION.md 2026-12-09), no data black, nothing drawn on
it. Saved as lossless WebP; each file is read back and must hold the same pixels. No model is run and nothing is
scored. Writes site/chips/: one WebP per point and season, chips.json and SHA256SUMS.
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
SIZE, CENTRE = 128, 64  # chip side and the point's pixel inside it, away from the grid edge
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


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def window_start(centre, length):
    """First row (or column) of the chip window: the point at CENTRE, moved inside the grid near its edge."""
    return min(max(centre - CENTRE, 0), length - SIZE)


def chip(src, row0, col0):
    window = ((row0, row0 + SIZE), (col0, col0 + SIZE))
    bands = src.read([3, 2, 1], window=window).astype("float64")  # file order blue, green, red, ...: red first
    assert [src.descriptions[i - 1] for i in (3, 2, 1)] == ["red", "green", "blue"], src.descriptions
    img = np.nan_to_num(np.clip(bands / STRETCH, 0, 1), nan=0)
    return np.round(img * 255).astype("uint8").transpose(1, 2, 0)


def save_lossless(pixels, path):
    Image.fromarray(pixels).save(path, lossless=True, quality=100, method=6)
    with Image.open(path) as back:
        if not np.array_equal(np.asarray(back.convert("RGB")), pixels):
            raise SystemExit(f"stop: {path.name} does not hold the same pixels")


def main(paths):
    files = dict(zip(COMPOSITES, map(Path, paths)))
    for season, (name, digest) in COMPOSITES.items():
        if files[season].name != name or sha256(files[season]) != digest:
            raise SystemExit(f"stop: {files[season]} is not the released {name}")
    key = {int(r["point_id"]): r for r in read_csv(f"{REF}_key.csv")}
    OUT.mkdir(parents=True, exist_ok=True)
    made, pixel = [], {}
    for season, path in files.items():
        with rasterio.open(path) as src:
            for pid in sorted(key):
                row, col = int(key[pid]["row"]), int(key[pid]["col"])
                row0, col0 = window_start(row, src.height), window_start(col, src.width)
                pixel[pid] = [col - col0, row - row0]
                name = f"point{pid:02d}_{season}.webp"
                save_lossless(chip(src, row0, col0), OUT / name)
                made.append(name)
    info = {
        "size_px": SIZE,
        "point_pixel": pixel,
        "stretch": f"reflectance 0-{STRETCH} shown as 0-255",
        "composites": {s: {"file": n, "sha256": d} for s, (n, d) in COMPOSITES.items()},
    }
    (OUT / "chips.json").write_text(json.dumps(info, separators=(",", ":")) + "\n", newline="\n")
    sums = [f"{sha256(OUT / n)}  {n}" for n in sorted(made + ["chips.json"])]
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: make_point_chips.py <dj2025 composite> <dj2026 composite>")
    main(sys.argv[1:])
