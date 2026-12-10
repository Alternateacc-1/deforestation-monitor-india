"""Synthetic inputs for a dry run of the yearly pipeline: no Sentinel-2 data and no network.

Usage: python scripts/data/make_dry_inputs.py <aoi> <after> [--after-composite]
Without --after-composite (in place of stage 0's estimate and before choice): estimate.json with 6 synthetic
acquisition dates, the before composite in inputs/, before_choice.json pointing at it, pair.json and dry_run.json.
With --after-composite (in place of the download of stage 1, after the gate's item check): the after composite, its
valid-observation count, download.json and the fetch.json record (dry_run.json is one of its outputs).
Everything else in a dry run is the real code: the quality gate, get_before_composite.py (it finds the file in
inputs/ and checks its sha256), the prediction with the released models, change, patches, drift and release.
The rasters are on the AOI's grid from configs/aois.yaml: forest-like reflectance with bare rectangles (more of them
in the after season), a small block without data and a small block with few observations, well inside the gate's
limits. Nothing made here is a result. The script stops in a folder that holds a real estimate.json.
"""

import argparse
import json

import numpy as np
import rasterio
from affine import Affine

from defmon import annual, bytecount, s2_items, seasons
from defmon.predict import FILE_BANDS, sha256

# rough reflectance of dry-season forest and of bare ground, in the order of FILE_BANDS (blue ... swir22)
FOREST = [0.03, 0.05, 0.03, 0.30, 0.15, 0.07]
BARE = [0.10, 0.14, 0.18, 0.24, 0.32, 0.26]
# bare rectangles as fractions of the grid (row start, col start, row end, col end); the after season has more
BARE_BEFORE = [(0.10, 0.10, 0.20, 0.25), (0.60, 0.55, 0.75, 0.70)]
BARE_AFTER = BARE_BEFORE + [(0.30, 0.40, 0.34, 0.46), (0.80, 0.15, 0.83, 0.19), (0.45, 0.80, 0.47, 0.82)]
DAYS = ["12-05", "12-10", "12-15", "12-20", "01-04", "01-14"]  # 6 dates in the season (Dec of year-1, Jan of year)


def block(shape, fractions):
    """Row and column slices of a rectangle given as fractions of the grid."""
    h, w = shape
    r0, c0, r1, c1 = fractions
    return slice(int(r0 * h), max(int(r1 * h), int(r0 * h) + 1)), slice(int(c0 * w), max(int(c1 * w), int(c0 * w) + 1))


def write(path, data, grid, nodata, descriptions=None, overview_resampling=None):
    """Cloud-Optimized GeoTIFF on the AOI grid (overviews as the real fetch makes them: NEAREST for the count)."""
    profile = {
        "driver": "COG",
        "height": data.shape[1],
        "width": data.shape[2],
        "count": data.shape[0],
        "dtype": data.dtype,
        "crs": grid["crs"],
        "transform": Affine(grid["res"], 0, grid["left"], 0, -grid["res"], grid["top"]),
        "nodata": nodata,
        "compress": "DEFLATE",
    }
    if overview_resampling:
        profile["overview_resampling"] = overview_resampling
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if descriptions:
            dst.descriptions = tuple(descriptions)


def composite(grid, rects, seed, no_data=None):
    """6 bands, float32: forest everywhere, bare inside `rects`, small noise, NaN in the `no_data` rectangle."""
    shape = (grid["height"], grid["width"])
    rng = np.random.default_rng(seed)
    bands = np.empty((6, *shape), "float32")
    for i in range(6):
        bands[i] = FOREST[i] + rng.normal(0, 0.005, shape).astype("float32")
        for r in rects:
            rows, cols = block(shape, r)
            bands[i, rows, cols] = BARE[i] + rng.normal(0, 0.005, bands[i, rows, cols].shape)
    if no_data:
        rows, cols = block(shape, no_data)
        bands[:, rows, cols] = np.nan
    return bands


def stage0(folder, aoi_name, aoi, before, after):
    est_path = folder / "estimate.json"
    if est_path.is_file() and not json.loads(est_path.read_text()).get("synthetic"):
        raise SystemExit(f"stop: {folder} holds a real estimate.json: a dry run needs its own WORK_DIR")
    (folder / "dry_run.json").write_text(json.dumps({"dry_run": True, "inputs": "synthetic, no Sentinel-2"}) + "\n")
    year = seasons.year(after)
    dates = [f"{year - 1 if d.startswith('12') else year}-{d}" for d in DAYS]
    items = [{"id": f"dry-{i + 1}", "datetime": f"{d}T05:20:00Z", "cloud_cover": 10.0} for i, d in enumerate(dates)]
    est = {
        "aoi": aoi_name,
        "season": after,
        "synthetic": True,
        "aoi_settings": s2_items.download_settings(aoi),
        "max_cloud_pct": s2_items.MAX_CLOUD,
        "cap_mb": bytecount.CAP_MB,
        "items": items,
        "total_mb": 0.0,
        "over_cap": False,
    }
    est_path.write_text(json.dumps(est, indent=1) + "\n")
    name = f"{aoi_name}_{before}_composite.tif"
    (folder / "inputs").mkdir(exist_ok=True)
    write(folder / "inputs" / name, composite(aoi["grid"], BARE_BEFORE, seed=1), aoi["grid"], np.nan, FILE_BANDS)
    annual.check_pair(folder, aoi_name, before, after)
    choice = {"season": before, "tag": "synthetic", "file": name, "sha256": sha256(folder / "inputs" / name)}
    choice["skipped"] = []
    (folder / "before_choice.json").write_text(json.dumps(choice, indent=1) + "\n")
    print(f"dry run: synthetic estimate.json, before composite inputs/{name}, before_choice.json")


def stage1(folder, aoi_name, aoi, after):
    if not (folder / "dry_run.json").is_file():
        raise SystemExit(f"stop: {folder} is not a dry-run folder: run without --after-composite first")
    annual.require_item_check(folder)  # as the real download: only after the gate's item check
    grid = aoi["grid"]
    comp = folder / f"{aoi_name}_{after}_composite.tif"
    count_path = folder / f"{aoi_name}_{after}_valid_count.tif"
    write(comp, composite(grid, BARE_AFTER, seed=2, no_data=(0.50, 0.50, 0.55, 0.55)), grid, np.nan, FILE_BANDS)
    count = np.full((1, grid["height"], grid["width"]), 6, "uint8")
    rows, cols = block(count.shape[1:], (0.05, 0.70, 0.15, 0.80))
    count[0, rows, cols] = 2  # fewer than 3 observations on about 1% of the grid
    rows, cols = block(count.shape[1:], (0.50, 0.50, 0.55, 0.55))
    count[0, rows, cols] = 0  # the block without data
    write(count_path, count, grid, None, overview_resampling="NEAREST")
    (folder / "download.json").write_text(json.dumps({"synthetic": True, "bytes": 0}) + "\n")
    inputs = {"estimate.json": folder / "estimate.json"}
    params = {"aoi": aoi_name, "season": after, "synthetic": True}
    outputs = [comp, count_path, folder / "download.json", folder / "dry_run.json"]
    annual.write_record(folder / "fetch.json", inputs, params, outputs)
    print(f"dry run: synthetic {comp.name}, {count_path.name}, download.json")


def main(aoi_name, after, after_composite=False):
    aoi = annual.load_aoi(aoi_name)
    folder = annual.work_dir(aoi_name, after)
    before = seasons.key(seasons.year(after) - 1)
    if after_composite:
        stage1(folder, aoi_name, aoi, after)
    else:
        stage0(folder, aoi_name, aoi, before, after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="synthetic inputs of a dry run", allow_abbrev=False)
    parser.add_argument("aoi")
    parser.add_argument("after")
    parser.add_argument("--after-composite", action="store_true", help="the after composite (stage 1)")
    args = parser.parse_args()
    main(args.aoi, args.after, args.after_composite)
