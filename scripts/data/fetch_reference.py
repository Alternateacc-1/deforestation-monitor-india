"""ESA WorldCover 2021 and Hansen GFC (lossyear, treecover2000) for an AOI, on the grid of its t2 composite."""

import math
import sys

import numpy as np
import rioxarray
import yaml
from rioxarray.merge import merge_arrays

from defmon.paths import ROOT

AOI = sys.argv[1]  # required: no default, so a bare run cannot overwrite the 10 km hasdeo files
HANSEN_VERSION = "GFC-2025-v1.13"  # latest on the GLAD download page, loss years 2001-2025

cfg = yaml.safe_load(open(ROOT / "configs" / "aois.yaml"))
min_lon, min_lat, max_lon, max_lat = cfg["aois"][AOI]["bbox"]

# tile names below only work for N / E coordinates (all our AOIs are in India)
# WorldCover: 3x3 degree tiles, named by the bottom-left corner. The bbox (+ the 0.01 deg margin used below) can
# cross a tile edge (Singrauli crosses 24 N), then all tiles it touches are read and put together.
pad = 0.01
wc_tiles = [
    f"N{la:02d}E{lo:03d}"
    for la in range(3 * math.floor((min_lat - pad) / 3), 3 * math.floor((max_lat + pad) / 3) + 1, 3)
    for lo in range(3 * math.floor((min_lon - pad) / 3), 3 * math.floor((max_lon + pad) / 3) + 1, 3)
]

# Hansen: 10x10 degree tiles, named by the top-left corner
h_lat = 10 * math.ceil(max_lat / 10)
h_lon = 10 * math.floor(min_lon / 10)
assert h_lat == 10 * math.ceil(min_lat / 10) and h_lon == 10 * math.floor(max_lon / 10), "bbox crosses a Hansen tile"
h_tile = f"{h_lat:02d}N_{h_lon:03d}E"

hansen_base = f"https://storage.googleapis.com/earthenginepartners-hansen/{HANSEN_VERSION}/Hansen_{HANSEN_VERSION}"
wc_base = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200"
layers = {
    "worldcover2021": [f"{wc_base}_{tile}_Map.tif" for tile in wc_tiles],
    "hansen_lossyear": f"{hansen_base}_lossyear_{h_tile}.tif",
    "hansen_treecover2000": f"{hansen_base}_treecover2000_{h_tile}.tif",
}

# target grid = the t2 composite (same CRS, transform and size)
target = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_t2_composite.tif")

out = {}
for name, urls in layers.items():
    parts = []
    for url in urls if isinstance(urls, list) else [urls]:
        print(f"{name}: {url}")
        # /vsicurl/ reads only the bytes we need, not the whole tile
        part = rioxarray.open_rasterio("/vsicurl/" + url).squeeze("band", drop=True)
        # clip a bit wider than the bbox (0.01 deg ~ 1 km) so the reprojection has no gaps at the edges
        parts.append(part.rio.clip_box(min_lon - pad, min_lat - pad, max_lon + pad, max_lat + pad))
    # WorldCover tiles share one lat/lon pixel lattice and touch edge to edge, so merging just places them side by side
    src = merge_arrays(parts) if len(parts) > 1 else parts[0]
    if src.rio.nodata is None:
        src = src.rio.write_nodata(255)  # Hansen files have no nodata set, 255 is never a real value
    # nearest, because these are class / year / percent codes - no averaging
    regrid = src.rio.reproject_match(target, resampling=0)  # 0 = Resampling.nearest
    path = ROOT / "data" / f"{AOI}_{name}.tif"
    regrid.rio.to_raster(path, driver="COG")
    out[name] = regrid.values
    print(f"  saved {path}  shape {regrid.shape}")

# WorldCover class mix (legend from the tile's own metadata)
legend = {
    10: "tree cover",
    20: "shrubland",
    30: "grassland",
    40: "cropland",
    50: "built-up",
    60: "bare / sparse veg",
    70: "snow and ice",
    80: "permanent water",
    90: "herbaceous wetland",
    95: "mangroves",
    100: "moss and lichen",
}
wc = out["worldcover2021"]
print("\nWorldCover 2021 class mix:")
for code, name in legend.items():
    pct = 100 * np.mean(wc == code)
    if pct > 0:
        print(f"  {code:3d} {name:20s} {pct:5.1f}%")
print(f"  nodata (0): {100 * np.mean(wc == 0):.2f}%")

# Hansen loss by year, counted on the 10 m grid (1 pixel = 0.01 ha)
loss = out["hansen_lossyear"]
tc = out["hansen_treecover2000"]
print(f"\nHansen treecover2000: mean {tc.mean():.1f}%, pixels >= 30% canopy: {100 * np.mean(tc >= 30):.1f}%")
print("Hansen loss by year (10 m pixels, ha):")
for v in range(1, 26):
    n = int(np.sum(loss == v))
    if n > 0:
        print(f"  {2000 + v}: {n:7d} px  {n * 0.01:7.1f} ha")
print(f"  total: {int(np.sum((loss >= 1) & (loss <= 25)))} px of {loss.size}")
