"""Download estimate for one AOI and season from metadata only (STAC search and COG block indexes), before any pixel
is fetched.

Usage: python scripts/data/estimate_download.py <aoi> <season>      (season key like dj2026)
Writes WORK_DIR/<aoi>/<year>/estimate.json: the AOI settings it was made for, the items, the MB per composite asset
(scl + 6 bands) and their total, checked against the cap (1300 MB per AOI and season). The TCI ("visual") MB, the
ceiling for a labelling page, is kept apart: not counted and not capped. Above the cap the file is still written,
marked over_cap, and the script stops with an error; fetch_composite.py refuses such a file, and one made for other
AOI settings or another cap.
"""

import json
import math
import sys

import rasterio
import yaml
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from defmon import annual, bytecount, s2_items, seasons
from defmon.paths import ROOT

ASSETS = ["scl", "blue", "green", "red", "nir", "swir16", "swir22"]  # same order as fetch_composite.py reads them
CRS = "EPSG:32644"  # UTM 44N, the CRS of AOIs given only as a lat/lon bbox (as in fetch_composite.py)


def grid_bounds(aoi):
    """CRS and (left, bottom, right, top) of the AOI's pixel grid, or of its bbox for AOIs without a grid."""
    if "grid" in aoi:
        g = aoi["grid"]
        return g["crs"], (g["left"], g["top"] - g["res"] * g["height"], g["left"] + g["res"] * g["width"], g["top"])
    return CRS, transform_bounds("EPSG:4326", CRS, *aoi["bbox"], densify_pts=21)


def asset_mb(href, crs, bounds, counter, visual=False):
    """MB GDAL reads for the blocks of one asset that the grid touches, plus the bytes read to open the file."""
    before = counter.bytes
    with rasterio.open(href) as src:
        assert src.crs.to_string() == crs, f"{href} is in {src.crs}"
        win = from_bounds(*bounds, src.transform)
        bh, bw = src.block_shapes[0]
        # first and last block row / col that the grid touches
        r0 = int(win.row_off // bh)
        r1 = min(math.ceil((win.row_off + win.height) / bh), math.ceil(src.height / bh)) - 1
        c0 = int(win.col_off // bw)
        c1 = min(math.ceil((win.col_off + win.width) / bw), math.ceil(src.width / bw)) - 1
        if visual:  # pixel-interleaved, so block_size of band 1 is the whole RGB block
            assert src.interleaving.name == "pixel", src.interleaving
        header = counter.bytes - before
        return (header + sum(src.block_size(1, i, j) for i in range(r0, r1 + 1) for j in range(c0, c1 + 1))) / 1e6


def main(aoi_name, season):
    cfg = yaml.safe_load(open(ROOT / "configs" / "aois.yaml"))
    aoi = cfg["aois"][aoi_name]
    crs, bounds = grid_bounds(aoi)
    out = annual.work_dir(aoi_name, season) / "estimate.json"
    if out.is_file():  # kept, so the fetch sees the same items; delete it to estimate again
        old = json.loads(out.read_text())
        if old.get("aoi_settings") != s2_items.download_settings(aoi) or old.get("cap_mb") != bytecount.CAP_MB:
            raise SystemExit(f"stop: {out} was made for other AOI settings or another cap; delete it to estimate again")
        if old["over_cap"]:
            raise SystemExit(f"stop: {out} is above the cap of {bytecount.CAP_MB} MB")
        print(f"estimate {aoi_name} {season}: {out} exists, skipped")
        return

    counter = bytecount.start()
    with rasterio.Env(CPL_DEBUG=True, GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        items = s2_items.full_cover_items(aoi, seasons.dates(season))
        mb = {a: 0.0 for a in ASSETS}
        tci = 0.0
        for it in items:
            for a in ASSETS:
                mb[a] += asset_mb(it.assets[a].href, crs, bounds, counter)
            tci += asset_mb(it.assets["visual"].href, crs, bounds, counter, visual=True)

    total = sum(mb.values())
    estimate = {
        "aoi": aoi_name,
        "season": season,
        "dates": seasons.dates(season),
        "aoi_settings": s2_items.download_settings(aoi),  # the fetch refuses the estimate if these change
        "max_cloud_pct": s2_items.MAX_CLOUD,  # the search's cloud limit, checked by the quality gate
        "items": [s2_items.item_record(it) for it in items],
        "asset_mb": {a: round(mb[a], 3) for a in ASSETS},
        "total_mb": round(total, 3),
        "cap_mb": bytecount.CAP_MB,
        "over_cap": total > bytecount.CAP_MB,
        "tci_mb": round(tci, 3),  # labelling-page ceiling only: not in the total, not capped
        "metadata_read_mb": round(counter.bytes / 1e6, 3),
    }
    out.write_text(json.dumps(estimate, indent=1) + "\n")
    print(f"{len(items)} items, estimate {total:.0f} MB (cap {bytecount.CAP_MB} MB), saved {out}")
    if estimate["over_cap"]:
        raise SystemExit(f"stop: the estimate {total:.0f} MB is above the cap of {bytecount.CAP_MB} MB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: estimate_download.py <aoi> <season>")
    main(sys.argv[1], sys.argv[2])
