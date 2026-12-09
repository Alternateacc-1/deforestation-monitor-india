"""One dry-season median composite of Sentinel-2 L2A (Earth Search) for an AOI.

With estimate_mb in aois.yaml the downloaded bytes are counted and the run stops once they pass 125% of the
estimate.
"""

import json
import sys

import folium
import matplotlib.pyplot as plt
import numpy as np
import rioxarray  # noqa: F401  (adds the .rio accessor used below)
import xarray as xr
import yaml
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.stac import configure_rio, load

from defmon import bytecount, s2_items
from defmon.paths import ROOT

SEASON = sys.argv[1]  # key in dry_seasons
AOI = sys.argv[2]  # key in aois; required: no default, so a bare run cannot overwrite the 10 km hasdeo files
CRS = "EPSG:32644"  # UTM 44N, checked: Hasdeo items are tile T44QPL, Singrauli items T44QPM, both in this CRS
BANDS = ["blue", "green", "red", "nir", "swir16", "swir22"]  # Earth Search asset keys
KEEP_SCL = [4, 5, 6]  # vegetation, not vegetated, water

cfg = yaml.safe_load(open(ROOT / "configs" / "aois.yaml"))
aoi = cfg["aois"][AOI]
bbox = aoi["bbox"]
start, end = cfg["dry_seasons"][SEASON]

# search: cloud < 40%, the AOI's S2 tile, footprint contains the whole grid (see s2_items.py)
items = s2_items.full_cover_items(aoi, [start, end])
print(
    f"items found (cloud < {s2_items.MAX_CLOUD}%, covering the whole grid): {len(items)}, "
    f"orbits {sorted({s2_items.orbit(it) for it in items})}"
)

# scale/offset come from the item metadata, not hard-coded
# all items must agree, otherwise the median would mix different scales
scale_offset = {}
for b in BANDS:
    rb = items[0].assets[b].extra_fields["raster:bands"][0]
    scale_offset[b] = (rb["scale"], rb["offset"])
    for it in items:
        rb2 = it.assets[b].extra_fields["raster:bands"][0]
        if (rb2["scale"], rb2["offset"]) != scale_offset[b]:
            raise ValueError(f"{it.id} has different scale/offset for {b}")

# byte counter: GDAL debug log of the reads. configure_rio passes CPL_DEBUG to odc-stac's read threads; it must run
# before load(), which takes the GDAL settings when it sets up the reads (checked: called after load, 0 bytes counted).
# cloud_defaults=True keeps odc's usual settings (HTTP retries etc.), which it only adds when nothing else is set.
estimate = aoi.get("estimate_mb", {}).get(SEASON)  # MB per asset, e.g. {"scl": 1.5, "blue": 123.6, ...}
counter = bytecount.start()
if estimate:
    configure_rio(cloud_defaults=True, CPL_DEBUG=True)

# load raw DNs at 10 m. nearest resampling so 20 m bands and SCL classes
# are copied, not blended with neighbours (or with nodata 0)
# pixel grid: either given exactly in the config, or derived from the lat/lon bbox (the 10 km AOI)
if "grid" in aoi:
    g = aoi["grid"]
    grid_args = {
        "geobox": GeoBox((g["height"], g["width"]), Affine(g["res"], 0, g["left"], 0, -g["res"], g["top"]), g["crs"])
    }
else:
    grid_args = {"bbox": bbox, "crs": CRS, "resolution": 10}
# chunks -> lazy load, data is only read when a band is computed below (keeps memory low on big AOIs).
# One chunk per scene and band (4096 px > any of our grids): with 1024 px chunks the big AOI downloaded the
# same file blocks ~2.5x over (4.0 GB instead of 1.6 GB), because chunk edges don't match the 512 px blocks.
ds = load(
    items,
    bands=BANDS + ["scl"],
    groupby="solar_day",  # merges items from the same day into one scene
    resampling="nearest",
    chunks={"x": 4096, "y": 4096},
    **grid_args,
)
n_scenes = ds.sizes["time"]
print(f"scenes after grouping by day: {n_scenes}")

done = []  # assets downloaded so far


def check_bytes(asset):
    # after each asset: stop if the download so far is more than 125% of the estimate for the same assets + 20 MB
    # (the 20 MB slack is for header re-reads, so the small 1-2 MB scl step can't stop falsely)
    if not estimate:
        return
    done.append(asset)
    expected = sum(estimate[a] for a in done)
    print(f"  downloaded so far {counter.bytes / 1e6:.1f} MB, estimate {expected:.1f} MB", flush=True)
    if counter.bytes / 1e6 > 1.25 * expected + 20:
        raise SystemExit(
            f"stop: download {counter.bytes / 1e6:.0f} MB is more than 125% of the estimate + 20 MB "
            f"({expected:.0f} MB) after {done}"
        )


# mask first (nodata DN = 0 and bad SCL classes), then apply scale/offset
good_scl = ds.scl.isin(KEEP_SCL).compute()
check_bytes("scl")
medians = []
for b in BANDS:  # one band at a time, so only one band's scenes are in memory
    dn = ds[b].compute()
    check_bytes(b)
    valid = good_scl & (dn != 0)
    scale, offset = scale_offset[b]
    refl = dn.astype("float32").where(valid) * scale + offset
    # per-pixel median over time, NaNs (masked) skipped
    medians.append(refl.median("time", skipna=True).astype("float32"))
    print(f"  {b} done")

comp = xr.concat(medians, dim="band")
comp = comp.assign_coords(band=BANDS)
comp.attrs = {"long_name": tuple(BANDS)}  # becomes the band names in the GeoTIFF

# valid-pixel stats
clear_per_scene = 100 * float(good_scl.mean())
comp_valid = 100 * float(comp.notnull().all("band").mean())
print(f"clear pixels per scene (avg): {clear_per_scene:.1f}%")
print(f"composite pixels with a value in all bands: {comp_valid:.2f}%")

# save as Cloud-Optimized GeoTIFF
(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "outputs").mkdir(exist_ok=True)
tif_path = ROOT / "data" / f"{AOI}_{SEASON}_composite.tif"
comp = comp.rio.write_crs(CRS).rio.write_nodata(np.nan)
comp.rio.to_raster(tif_path, driver="COG")

# true-colour PNG, reflectance 0-0.3 stretched to 0-1
rgb = comp.sel(band=["red", "green", "blue"])
rgb_img = np.clip(rgb.values.transpose(1, 2, 0) / 0.3, 0, 1)
rgb_img = np.nan_to_num(rgb_img, nan=0)
png_path = ROOT / "outputs" / f"{AOI}_{SEASON}_truecolor.png"
plt.imsave(png_path, rgb_img)

# folium map: reproject RGB to lat/lon for the overlay
# (folium stretches the image in web mercator: a small shift at the edges of a 28 km box, fine for a quick look)
rgb_ll = rgb.rio.reproject("EPSG:4326")
ll_img = np.nan_to_num(np.clip(rgb_ll.values.transpose(1, 2, 0) / 0.3, 0, 1), nan=0)
left, bottom, right, top = rgb_ll.rio.bounds()
m = folium.Map(location=[(bottom + top) / 2, (left + right) / 2], zoom_start=13)
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri World Imagery",
    name="Esri satellite",
).add_to(m)
folium.raster_layers.ImageOverlay(
    ll_img, bounds=[[bottom, left], [top, right]], opacity=0.9, name=f"S2 composite {SEASON}"
).add_to(m)
folium.LayerControl().add_to(m)
html_path = ROOT / "outputs" / f"{AOI}_{SEASON}_map.html"
m.save(html_path)

if estimate:
    total = sum(estimate[a] for a in done)
    print(f"downloaded {counter.bytes / 1e6:.0f} MB in {counter.requests} range requests (estimate {total:.0f} MB)")
    (ROOT / "outputs" / f"{AOI}_{SEASON}_download.json").write_text(
        json.dumps(
            {
                "bytes": counter.bytes,
                "requests": counter.requests,
                "estimate_mb": estimate,
                "items": [it.id for it in items],
            },
            indent=1,
        )
    )
print("outputs:")
print(" ", tif_path)
print(" ", png_path)
print(" ", html_path)
