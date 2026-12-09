"""Mean Dynamic World "trees" probability over one dry season, on the grid of the AOI's t2 composite.

Needs Earth Engine: run `earthengine authenticate` and set EE_PROJECT to your cloud project id.
"""

import math
import os
import sys
import urllib.request

import numpy as np
import rioxarray
import yaml
from rioxarray.merge import merge_arrays

from defmon import s2_items
from defmon.paths import ROOT

SEASON = sys.argv[1]
AOI = sys.argv[2]  # required: no default, so a bare run cannot overwrite the 10 km hasdeo files
EE_PROJECT = os.environ.get("EE_PROJECT", "").strip()
if not EE_PROJECT:
    sys.exit("stop: set EE_PROJECT to your Earth Engine cloud project id first (this script needs Earth Engine)")
import ee  # noqa: E402  (after the check: earthengine-api is an optional extra)

cfg = yaml.safe_load(open(ROOT / "configs" / "aois.yaml"))
aoi = cfg["aois"][AOI]
min_lon, min_lat, max_lon, max_lat = aoi["bbox"]
start, end = cfg["dry_seasons"][SEASON]

ee.Initialize(project=EE_PROJECT)
ee.data.setDefaultWorkloadTag("dw-labels")  # so the usage shows up under this tag in the Cloud console

# target grid = the t2 composite
target = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_t2_composite.tif").isel(band=0)

# top-left corner of the t2 grid (x/y coords are pixel centres, so shift by half a pixel)
left, top = float(target.x[0]) - 5, float(target.y[0]) + 5
pad = 10  # extra pixels on each side, so the bilinear step has no gaps at the edges
region = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])  # only used to pick images

# season end in the yaml is inclusive, filterDate end is exclusive -> add one day
dw = (
    ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
    .filterBounds(region)
    .filterDate(start, ee.Date(end).advance(1, "day"))
    .select("trees")
)
s2_tile = cfg["aois"][AOI].get("s2_tile")  # e.g. MGRS-44QPL
if s2_tile:  # same S2 tile as the composite; DW image ids end with the tile, e.g. ..._T44QPL
    dw = dw.filter(ee.Filter.stringEndsWith("system:index", "T" + s2_tile.replace("MGRS-", "")))
# only DW images from the orbit(s) of the composite's items (s2_items.py). A tile can be seen from two orbits; in
# Singrauli the neighbouring one covers only a strip of the grid, so that strip would get extra DW dates.
# DW image ids are the S2 image ids, and the S2 collection in EE has the orbit number, so filter through that.
orbits = sorted({s2_items.orbit(it) for it in s2_items.full_cover_items(aoi, [start, end])})
s2 = (
    ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
    .filterBounds(region)
    .filterDate(start, ee.Date(end).advance(1, "day"))
    .filter(ee.Filter.inList("SENSING_ORBIT_NUMBER", orbits))
)
dw = dw.filter(ee.Filter.inList("system:index", s2.aggregate_array("system:index")))
print(f"composite orbit(s): {orbits}")
print(f"{AOI} {SEASON}: {dw.size().getInfo()} Dynamic World images ({start} to {end})")

# per-pixel mean (cloud-masked pixels are skipped) + how many images went into it
trees_mean = dw.mean().rename("trees_mean").toFloat()
n_obs = dw.count().rename("n_obs").toFloat()
img = trees_mean.addBands(n_obs)

# download on a 10 m UTM 44N grid anchored on the t2 grid corner (minus the padding). DW's own grid is
# the same 10 m lattice (checked), so EE should not need to resample.
# Note: the python client only reads "crs_transform" (snake case) here - "crsTransform" is silently
# dropped and EE falls back to 1 m pixels. With crs + crs_transform + dimensions EE cuts out exactly
# this rectangle (region is ignored then).
# Direct download limit is 48 MB. Small AOI = ~4 MB in one go; big AOI is split into horizontal strips.
width = target.sizes["x"] + 2 * pad
height = target.sizes["y"] + 2 * pad
n_parts = math.ceil(width * height * 2 * 4 / 40e6)  # 2 float32 bands, keep each part under ~40 MB
rows_per_part = math.ceil(height / n_parts)
parts = []
for i in range(n_parts):
    r0 = i * rows_per_part
    rows = min(rows_per_part, height - r0)
    part_top = top + pad * 10 - r0 * 10
    url = img.getDownloadURL(
        {
            "crs": "EPSG:32644",
            "crs_transform": [10, 0, left - pad * 10, 0, -10, part_top],
            "dimensions": [width, rows],  # width, height
            "format": "GEO_TIFF",
        }
    )
    part_path = ROOT / "data" / f"{AOI}_{SEASON}_dw_trees_raw{i}.tif"
    urllib.request.urlretrieve(url, part_path)
    print(f"downloaded part {i + 1}/{n_parts}: {part_path.name} ({part_path.stat().st_size / 1e6:.1f} MB)")
    da = rioxarray.open_rasterio(part_path).load()  # read into memory, so the file can be deleted later
    parts.append(da.where(np.isfinite(da)).rio.write_nodata(np.nan))  # EE writes no-data as -inf, make it NaN
    da.close()
raw = merge_arrays(parts) if n_parts > 1 else parts[0]  # strips sit edge to edge on the same lattice

# regrid onto the t2 grid: bilinear for the probability, nearest for the count
prob = raw.sel(band=1).rio.reproject_match(target, resampling=1)  # 1 = bilinear
count = raw.sel(band=2).rio.reproject_match(target, resampling=0)  # 0 = nearest

# the lattices line up, so bilinear should give back the same values as nearest - check it
prob_nn = raw.sel(band=1).rio.reproject_match(target, resampling=0)
print(f"max |bilinear - nearest| = {float(np.nanmax(np.abs(prob.values - prob_nn.values))):.2e}")

out = prob.expand_dims(band=[1])
out_path = ROOT / "data" / f"{AOI}_{SEASON}_dw_trees.tif"
out.rio.to_raster(out_path, driver="COG")
count.expand_dims(band=[1]).rio.to_raster(ROOT / "data" / f"{AOI}_{SEASON}_dw_count.tif", driver="COG")
for i in range(n_parts):
    (ROOT / "data" / f"{AOI}_{SEASON}_dw_trees_raw{i}.tif").unlink()  # raw padded parts not needed any more

p = prob.values
c = count.values
print(f"saved {out_path}  shape {p.shape}")
print(f"  pixels without a value: {100 * np.mean(np.isnan(p)):.2f}%")
print(f"  images per pixel: min {np.nanmin(c):.0f}, median {np.nanmedian(c):.0f}, max {np.nanmax(c):.0f}")
print(f"  trees mean: median {np.nanmedian(p):.3f}, max {np.nanmax(p):.3f}")
print(
    f"  > 0.6: {100 * np.mean(p > 0.6):.1f}%   < 0.2: {100 * np.mean(p < 0.2):.1f}%   "
    f"in between: {100 * np.mean((p >= 0.2) & (p <= 0.6)):.1f}%"
)
