"""One dry-season median composite of Sentinel-2 L2A (Earth Search) for an AOI, plus a count of valid observations.

Usage: python scripts/data/fetch_composite.py <aoi> <season> [--no-preview]      (season key like dj2026)
Needs WORK_DIR/<aoi>/<year>/estimate.json from estimate_download.py: without it, or with an estimate above the cap,
nothing is requested. The items must be the ones in the estimate. The downloaded bytes are counted and the run stops
once they pass 125% of the estimate for the assets read so far + 20 MB (checked after each asset, so at most one
asset can be read past that point).
Writes <aoi>_<season>_composite.tif (6 bands) and <aoi>_<season>_valid_count.tif into the work folder; without
--no-preview also a true-colour PNG and an Esri map page into its preview/ folder (never part of a release).
The Phase 1 composites carry the old season names: data/<aoi>_t1_composite.tif = this output for dj2023.
"""

import argparse
import json

import folium
import matplotlib.pyplot as plt
import numpy as np
import rioxarray  # noqa: F401  (adds the .rio accessor used below)
import xarray as xr
import yaml
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.stac import configure_rio, load

from defmon import annual, bytecount, s2_items, seasons
from defmon.paths import ROOT

CRS = "EPSG:32644"  # UTM 44N, checked: Hasdeo items are tile T44QPL, Singrauli items T44QPM, both in this CRS
BANDS = ["blue", "green", "red", "nir", "swir16", "swir22"]  # Earth Search asset keys
KEEP_SCL = [4, 5, 6]  # vegetation, not vegetated, water


def read_estimate(folder, aoi_name, season, aoi):
    """estimate.json of this AOI and season; stops if it is missing, for another season or other AOI settings, made
    with another cap, or above the cap."""
    path = folder / "estimate.json"
    if not path.is_file():
        raise SystemExit(f"stop: {path} not found, run estimate_download.py {aoi_name} {season} first")
    est = json.loads(path.read_text())
    if est["aoi"] != aoi_name or est["season"] != season:
        raise SystemExit(f"stop: {path} is for {est['aoi']} {est['season']}, not {aoi_name} {season}")
    if est.get("aoi_settings") != s2_items.download_settings(aoi) or est.get("cap_mb") != bytecount.CAP_MB:
        raise SystemExit(f"stop: {path} was made for other AOI settings or another cap; delete it and estimate again")
    if est["over_cap"] or est["total_mb"] > bytecount.CAP_MB:
        raise SystemExit(f"stop: the estimate in {path} is above the cap of {bytecount.CAP_MB} MB")
    return est


def scale_offsets(items):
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
    return scale_offset


def make_composite(ds, scale_offset, check_bytes):
    """Per-pixel median reflectance of each band, and the number of scenes valid in all 6 bands.

    A value counts for a band where the scene's SCL class is kept and the band's DN is not 0 (nodata). The count
    layer is stricter: SCL kept and all 6 DNs not 0, so every band's median has at least that many values.
    check_bytes(asset) runs after each asset is read.
    """
    # mask first (nodata DN = 0 and bad SCL classes), then apply scale/offset
    good_scl = ds.scl.isin(KEEP_SCL).compute()
    check_bytes("scl")
    all_valid = good_scl.copy()
    medians = []
    for b in BANDS:  # one band at a time, so only one band's scenes are in memory
        dn = ds[b].compute()
        check_bytes(b)
        valid = good_scl & (dn != 0)
        all_valid = all_valid & (dn != 0)
        scale, offset = scale_offset[b]
        refl = dn.astype("float32").where(valid) * scale + offset
        # per-pixel median over time, NaNs (masked) skipped
        medians.append(refl.median("time", skipna=True).astype("float32"))
        print(f"  {b} done", flush=True)

    comp = xr.concat(medians, dim="band")
    comp = comp.assign_coords(band=BANDS)
    comp.attrs = {"long_name": tuple(BANDS)}  # becomes the band names in the GeoTIFF
    count = all_valid.sum("time").astype("uint8")
    stats = {
        "clear_pixels_per_scene_pct": 100 * float(good_scl.mean()),
        "composite_valid_all_bands_pct": 100 * float(comp.notnull().all("band").mean()),
    }
    return comp, count, stats


def write_preview(comp, folder, aoi_name, season):
    """True-colour PNG and an Esri map page, for a quick look on the laptop only."""
    folder.mkdir(exist_ok=True)
    # true-colour PNG, reflectance 0-0.3 stretched to 0-1
    rgb = comp.sel(band=["red", "green", "blue"])
    rgb_img = np.nan_to_num(np.clip(rgb.values.transpose(1, 2, 0) / 0.3, 0, 1), nan=0)
    plt.imsave(folder / f"{aoi_name}_{season}_truecolor.png", rgb_img)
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
        ll_img, bounds=[[bottom, left], [top, right]], opacity=0.9, name=f"S2 composite {season}"
    ).add_to(m)
    folium.LayerControl().add_to(m)
    m.save(folder / f"{aoi_name}_{season}_map.html")


def main(aoi_name, season, preview=True):
    folder = annual.work_dir(aoi_name, season)
    cfg = yaml.safe_load(open(ROOT / "configs" / "aois.yaml"))
    aoi = cfg["aois"][aoi_name]
    est = read_estimate(folder, aoi_name, season, aoi)  # before any network request
    record = folder / "fetch.json"
    tif_path = folder / f"{aoi_name}_{season}_composite.tif"
    count_path = folder / f"{aoi_name}_{season}_valid_count.tif"
    inputs = {"estimate.json": folder / "estimate.json"}
    params = {"aoi": aoi_name, "season": season}
    if annual.up_to_date(record, inputs, params):
        print(f"fetch {aoi_name} {season}: up to date, skipped (no download)")
        return

    # search: cloud < 40%, the AOI's S2 tile, footprint contains the whole grid (see s2_items.py)
    items = s2_items.full_cover_items(aoi, seasons.dates(season))
    if sorted(it.id for it in items) != sorted(i["id"] for i in est["items"]):
        raise SystemExit("stop: the items found now differ from estimate.json; delete it and re-run the estimate")
    print(f"items (the {len(items)} of estimate.json), orbits {sorted({s2_items.orbit(it) for it in items})}")
    scale_offset = scale_offsets(items)

    # byte counter: GDAL debug log of the reads. configure_rio passes CPL_DEBUG to odc-stac's read threads; it must run
    # before load(), which takes the GDAL settings when it sets up the reads (checked: called after load, 0 bytes
    # counted). cloud_defaults=True keeps odc's usual settings (HTTP retries etc.), which it only adds when nothing
    # else is set.
    counter = bytecount.start()
    configure_rio(cloud_defaults=True, CPL_DEBUG=True)

    # load raw DNs at 10 m. nearest resampling so 20 m bands and SCL classes
    # are copied, not blended with neighbours (or with nodata 0)
    # pixel grid: either given exactly in the config, or derived from the lat/lon bbox (the 10 km AOI)
    if "grid" in aoi:
        g = aoi["grid"]
        geobox = GeoBox((g["height"], g["width"]), Affine(g["res"], 0, g["left"], 0, -g["res"], g["top"]), g["crs"])
        grid_args = {"geobox": geobox}
    else:
        grid_args = {"bbox": aoi["bbox"], "crs": CRS, "resolution": 10}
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
    print(f"scenes after grouping by day: {ds.sizes['time']}")

    done = []  # assets downloaded so far

    def check_bytes(asset):
        # after each asset: stop if the download so far is more than 125% of the estimate for the same assets + 20 MB
        done.append(asset)
        expected = sum(est["asset_mb"][a] for a in done)
        print(f"  downloaded so far {counter.bytes / 1e6:.1f} MB, estimate {expected:.1f} MB", flush=True)
        if bytecount.over_limit(counter.bytes, expected):
            raise SystemExit(
                f"stop: download {counter.bytes / 1e6:.0f} MB is more than 125% of the estimate + 20 MB "
                f"({expected:.0f} MB) after {done}"
            )

    comp, count, stats = make_composite(ds, scale_offset, check_bytes)

    # save as Cloud-Optimized GeoTIFFs (the composite exactly as in Phase 1)
    comp.rio.write_crs(CRS).rio.write_nodata(np.nan).rio.to_raster(tif_path, driver="COG")
    count = count.expand_dims(band=[1]).rio.write_crs(CRS)
    count.rio.to_raster(count_path, driver="COG", OVERVIEW_RESAMPLING="NEAREST")  # counts are classes, not blended
    if preview:
        write_preview(comp, folder / "preview", aoi_name, season)

    # numbers go to a file, not to the log
    download = {
        "bytes": counter.bytes,
        "requests": counter.requests,
        "estimate_total_mb": est["total_mb"],
        "scenes": ds.sizes["time"],
        "items": [s2_items.item_record(it) for it in items],
        **stats,
    }
    (folder / "download.json").write_text(json.dumps(download, indent=1) + "\n")
    annual.write_record(record, inputs, params, [tif_path, count_path, folder / "download.json"])
    print(f"downloaded {counter.bytes / 1e6:.0f} MB in {counter.requests} range requests")
    print(f"saved {tif_path.name}, {count_path.name}, download.json in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="median composite of one season", allow_abbrev=False)
    parser.add_argument("aoi")
    parser.add_argument("season")
    parser.add_argument("--no-preview", action="store_true", help="no true-colour PNG and no Esri map page")
    args = parser.parse_args()
    main(args.aoi, args.season, preview=not args.no_preview)
