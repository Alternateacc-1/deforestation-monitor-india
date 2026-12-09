"""Provenance manifest for one AOI: STAC item ids, package versions, git commit and md5 of the data files.

Metadata only. Dynamic World image ids are added when EE_PROJECT is set (Earth Engine access).
"""

import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import rasterio
import yaml

from defmon import s2_items
from defmon.paths import ROOT

AOI = sys.argv[1] if len(sys.argv) > 1 else "hasdeo_large"
OUT = sys.argv[2] if len(sys.argv) > 2 else None  # default: docs/manifest_<aoi>.json
SEASONS = ["t1", "t2"]
BANDS = ["blue", "green", "red", "nir", "swir16", "swir22"]
EE_PROJECT = os.environ.get("EE_PROJECT", "").strip()  # empty = no Earth Engine, Dynamic World not recorded
DW_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"
HANSEN_VERSION = "GFC-2025-v1.13"  # same as fetch_reference.py
HANSEN_BASE = f"https://storage.googleapis.com/earthenginepartners-hansen/{HANSEN_VERSION}/Hansen_{HANSEN_VERSION}"
PACKAGES = [
    "numpy",
    "rasterio",
    "odc-stac",
    "odc-geo",
    "pystac-client",
    "rioxarray",
    "xarray",
    "earthengine-api",
    "torch",
    "segmentation-models-pytorch",
]

cfg = yaml.safe_load(open(ROOT / "configs" / "aois.yaml"))
aoi = cfg["aois"][AOI]

# same tile names and URLs as fetch_reference.py builds (WorldCover 3 deg tiles from the bottom-left corner, bbox +
# 0.01 deg; Hansen 10 deg tile from the top-left corner)
min_lon, min_lat, max_lon, max_lat = aoi["bbox"]
pad = 0.01
wc_tiles = [
    f"N{la:02d}E{lo:03d}"
    for la in range(3 * math.floor((min_lat - pad) / 3), 3 * math.floor((max_lat + pad) / 3) + 1, 3)
    for lo in range(3 * math.floor((min_lon - pad) / 3), 3 * math.floor((max_lon + pad) / 3) + 1, 3)
]
WC_BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200"
WORLDCOVER_URLS = [f"{WC_BASE}_{t}_Map.tif" for t in wc_tiles]
h_tile = f"{10 * math.ceil(max_lat / 10):02d}N_{10 * math.floor(min_lon / 10):03d}E"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def solar_day(item):
    # local solar date: UTC time shifted by longitude / 15 hours (item centroid), like groupby="solar_day"
    t = datetime.fromisoformat(item.properties["datetime"].replace("Z", "+00:00"))
    lon = item.properties["proj:centroid"]["lon"]
    return (t + timedelta(hours=lon / 15)).date().isoformat()


def installed_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:  # e.g. earthengine-api, an optional extra
        return "not installed"


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


manifest = {
    "aoi": AOI,
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "manifest_made_at_commit": git("rev-parse", "HEAD"),
    "manifest_tree_clean": git("status", "--porcelain", "--", ".", ":!docs/manifest_*.json") == "",  # manifest left out
    "note": "data/ is not in git: data files are identified by md5 (data_files_md5), not by commit",
    "grid": aoi["grid"],
    "search_bbox": aoi["bbox"],
    "versions": {
        "python": sys.version.split()[0],
        "gdal": rasterio.__gdal_version__,
        **{p: installed_version(p) for p in PACKAGES},
    },
}

# Sentinel-2 items, the same list as fetch_composite.py (s2_items.full_cover_items)
manifest["sentinel2"] = {}
for season in SEASONS:
    start, end = cfg["dry_seasons"][season]
    items = s2_items.full_cover_items(aoi, [start, end])
    manifest["sentinel2"][season] = {
        "stac_url": s2_items.STAC_URL,
        "search": {
            "collections": [s2_items.COLLECTION],
            "bbox": s2_items.grid_envelope(aoi),
            "datetime": f"{start}/{end}",
            "query": {"eo:cloud_cover": {"lt": s2_items.MAX_CLOUD}, "grid:code": {"eq": aoi["s2_tile"]}},
            "kept": "only items whose footprint contains the whole grid envelope (s2_items.py)",
        },
        "orbits": sorted({s2_items.orbit(it) for it in items}),
        "n_items": len(items),
        "n_scenes_solar_day": len({solar_day(it) for it in items}),
        "items": [
            {
                "id": it.id,
                "datetime": it.properties["datetime"],
                "solar_day": solar_day(it),
                "grid_code": it.properties["grid:code"],
                "processing_baseline": it.properties["s2:processing_baseline"],
                "cloud_cover": it.properties["eo:cloud_cover"],
                "scale_offset": {
                    b: [
                        it.assets[b].extra_fields["raster:bands"][0]["scale"],
                        it.assets[b].extra_fields["raster:bands"][0]["offset"],
                    ]
                    for b in BANDS
                },
            }
            for it in items
        ],
    }
    print(f"S2 {season}: {len(items)} items, {manifest['sentinel2'][season]['n_scenes_solar_day']} solar days")

# Dynamic World image ids, same filters as export_dynamic_world.py (bbox, dates, S2 tile, composite's orbit)
if not EE_PROJECT:
    manifest["dynamic_world"] = "not recorded in this run (no Earth Engine access)"
    print("DW: not recorded (EE_PROJECT not set, no Earth Engine access)")
    SEASONS_DW = []
else:
    import ee  # only here, so the script also runs where earthengine-api is not installed

    ee.Initialize(project=EE_PROJECT)
    ee.data.setDefaultWorkloadTag("dw-labels")
    region = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])
    tile = "T" + aoi["s2_tile"].replace("MGRS-", "")
    manifest["dynamic_world"] = {}
    SEASONS_DW = SEASONS
for season in SEASONS_DW:
    start, end = cfg["dry_seasons"][season]
    orbits = manifest["sentinel2"][season]["orbits"]
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(region)
        .filterDate(start, ee.Date(end).advance(1, "day"))
        .filter(ee.Filter.inList("SENSING_ORBIT_NUMBER", orbits))
    )
    dw = (
        ee.ImageCollection(DW_COLLECTION)
        .filterBounds(region)
        .filterDate(start, ee.Date(end).advance(1, "day"))
        .filter(ee.Filter.stringEndsWith("system:index", tile))
        .filter(ee.Filter.inList("system:index", s2.aggregate_array("system:index")))
    )
    ids = sorted(dw.aggregate_array("system:index").getInfo())
    manifest["dynamic_world"][season] = {
        "collection": DW_COLLECTION,
        "band": "trees",
        "reducer": "mean",
        "date_filter": [start, end + " (inclusive)"],
        "tile_filter": tile,
        "orbit_filter": orbits,
        "n_images": len(ids),
        "image_ids": ids,
    }
    print(f"DW {season}: {len(ids)} images")

manifest["reference"] = {
    "worldcover": {"product": "ESA WorldCover 2021 v200", "urls": WORLDCOVER_URLS},
    "hansen": {
        "version": HANSEN_VERSION,
        "lossyear_url": f"{HANSEN_BASE}_lossyear_{h_tile}.tif",
        "treecover2000_url": f"{HANSEN_BASE}_treecover2000_{h_tile}.tif",
    },
}
manifest["labels"] = {
    "current": "forest = DW > 0.6 and WC = 10; "
    "non-forest = (DW < 0.2 and WC not 10 and not 0) or (DW < 0.1 and WC = 10); else 255",
    "v1": "forest = DW > 0.6 and WC = 10; non-forest = DW < 0.2 and WC not 10 and not 0; else 255",
}

# md5 of every data file described above (v1 labels and splits exist only for the Hasdeo training AOI)
files = [f"{AOI}_{s}_{k}.tif" for s in SEASONS for k in ["composite", "dw_trees", "dw_count", "labels"]]
files += [f"{AOI}_worldcover2021.tif", f"{AOI}_hansen_lossyear.tif", f"{AOI}_hansen_treecover2000.tif"]
if AOI == "hasdeo_large":
    files += [f"{AOI}_{s}_labels_v1.tif" for s in SEASONS] + [f"{AOI}_splits.csv"]
    files += [f"{AOI}_cv_folds.csv", f"{AOI}_cv_tiles.csv"]  # the CV folds behind every out-of-fold result
manifest["data_files_md5"] = {f"data/{f}": md5(ROOT / "data" / f) for f in files}

# deployed models (trained on hasdeo_large, used for every map) and their metrics json (band stats, NDVI threshold)
if AOI == "hasdeo_large":
    models = [f"models/unet_all_seed{k}_v2.pt" for k in range(3)] + ["models/lgbm_all_v2.txt"]
    models += [f"metrics/unet_all_seed{k}_v2.json" for k in range(3)]
    models += ["metrics/lgbm_all_v2.json", "metrics/ndvi_all_v2.json"]
    manifest["model_files_md5"] = {f"outputs/{f}": md5(ROOT / "outputs" / f) for f in models}
manifest["reference_points"] = "hand labels and point keys: reference/ (sha256 in reference/SHA256SUMS)"

out = Path(OUT) if OUT else ROOT / "docs" / f"manifest_{AOI}.json"
out.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
print(
    f"saved {out} ({out.stat().st_size / 1e3:.1f} kB), made at commit {manifest['manifest_made_at_commit'][:7]}, "
    f"tree clean {manifest['manifest_tree_clean']}"
)
