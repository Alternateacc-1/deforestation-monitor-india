"""Collect the files of a yearly run into WORK_DIR/<aoi>/<year>/release/, the folder a release is made from.

Usage: python scripts/data/make_release.py <aoi> <before> <after>
Copies the rasters (all Cloud-Optimized GeoTIFFs: the new composite for next year's run, its valid-observation count,
both forest probability maps, the 1 ha and 0.5 ha change maps), the patches GeoJSON and the chips (as chips.zip,
because release files cannot sit in folders), and writes a flat static STAC catalog, run_manifest.json,
summary.md and SHA256SUMS. The STAC catalog is validated with the schema copies inside pystac (no download) and
every .tif must have the COG layout, else the stage stops. Only the sha256 of SHA256SUMS is printed.

Only files made by the stages of this folder are released: the records of the prediction (CPU, 4 threads), change
and patches stages must exist, models.json must say CPU with 4 threads, and every copied file must still have the
sha256 its stage recorded. The fetch and before-composite records are checked when the folder has them; a folder
without them (composites copied in by hand, as in a test run) says so in the manifest.
"""

import datetime as dt
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pystac
import rasterio
from pystac.extensions.projection import ProjectionExtension
from pystac.layout import TemplateLayoutStrategy
from pystac.validation import JsonSchemaSTACValidator, set_validator
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping, shape

from defmon import annual, seasons
from defmon import change as C
from defmon.predict import sha256

REPO = Path(__file__).resolve().parents[2]  # the code, for the git commit
FRAMING = "Detected canopy change with stated uncertainty."
ACCURACY = "Accuracy statement: not fixed yet; it is added before the first published yearly run."
LICENCE = "CC-BY-4.0"


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def zip_chips(chips, out):
    """chips.zip with sorted names and fixed timestamps, so the same chips always give the same file."""
    with zipfile.ZipFile(out, "w") as z:
        for path in sorted(chips.glob("*.png")):
            info = zipfile.ZipInfo(path.name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, path.read_bytes())


def season_times(season):
    start, end = seasons.dates(season)
    return dt.datetime.fromisoformat(f"{start}T00:00:00+00:00"), dt.datetime.fromisoformat(f"{end}T23:59:59+00:00")


def stac_item(item_id, seasons_used, assets, grid_file):
    """STAC item over the grid of `grid_file`, spanning the given seasons, with the projection extension."""
    with rasterio.open(grid_file) as src:
        crs, transform, shp = src.crs, src.transform, src.shape
        footprint = transform_geom(crs, "EPSG:4326", mapping(box(*src.bounds)))
    start = season_times(seasons_used[0])[0]
    end = season_times(seasons_used[-1])[1]
    item = pystac.Item(
        id=item_id,
        geometry=footprint,
        bbox=list(shape(footprint).bounds),
        datetime=None,
        properties={"license": LICENCE},
        start_datetime=start,
        end_datetime=end,
    )
    proj = ProjectionExtension.ext(item, add_if_missing=True)
    proj.code = crs.to_string()
    proj.shape = list(shp)
    proj.transform = list(transform)[:6]
    for key, (path, media, title) in assets.items():
        item.add_asset(key, pystac.Asset(href=f"./{path.name}", media_type=media, title=title, roles=["data"]))
    return item


def write_stac(release, aoi, before, after, files):
    """Flat self-contained catalog: catalog.json and one JSON per item, next to the data files."""
    cog = pystac.MediaType.COG
    cat = pystac.Catalog(
        id=f"{aoi}_{before}_{after}", description=f"Yearly canopy-change run, {aoi}, {before} to {after}"
    )
    after_assets = {
        "composite": (files["composite"], cog, f"Sentinel-2 median composite {after} (6 bands)"),
        "forest_prob": (files["prob_after"], cog, f"U-Net forest score {after}"),
    }
    if "count" in files:
        after_assets["valid_count"] = (files["count"], cog, f"valid observations per pixel {after}")
    cat.add_item(stac_item(f"{aoi}_{after}", [after], after_assets, files["composite"]))
    before_assets = {"forest_prob": (files["prob_before"], cog, f"U-Net forest score {before}")}
    cat.add_item(stac_item(f"{aoi}_{before}", [before], before_assets, files["prob_before"]))
    change_assets = {
        "change": (files["change"], cog, "canopy change, 1 ha patches (1 change, 0 none, 255 no data)"),
        "change_05ha": (files["change_05ha"], cog, "canopy change, 0.5 ha patches (sensitivity only)"),
        "patches": (files["patches"], pystac.MediaType.GEOJSON, "change patches (EPSG:4326)"),
        "chips": (files["chips"], "application/zip", "before / after image chips per patch (PNG)"),
    }
    cat.add_item(stac_item(f"{aoi}_{before}_{after}_change", [before, after], change_assets, files["change"]))
    cat.normalize_hrefs(str(release), strategy=TemplateLayoutStrategy(item_template="${id}.json"))
    cat.save(catalog_type=pystac.CatalogType.SELF_CONTAINED)
    return [release / "catalog.json", *(release / f"{it.id}.json" for it in cat.get_items())]


def validate_stac(catalog_path):
    """validate_all() with the schema copies shipped in pystac; any attempt to fetch a schema online is an error."""
    set_validator(JsonSchemaSTACValidator(allow_list=[]))
    pystac.Catalog.from_file(str(catalog_path)).validate_all()


def overview_resampling(name):
    """How the overviews of a released raster must be made; None for the composite, which is copied unchanged."""
    if name.endswith(("_change.tif", "_change_05ha.tif", "_valid_count.tif")):
        return "NEAREST"  # classes and counts are never blended
    if name.endswith("_forest_prob.tif"):
        return "AVERAGE"
    return None


def check_cogs(folder):
    for path in sorted(folder.glob("*.tif")):
        with rasterio.open(path) as src:
            tags = src.tags(ns="IMAGE_STRUCTURE")
            has_overviews = bool(src.overviews(1))
        if tags.get("LAYOUT") != "COG":
            raise SystemExit(f"stop: {path.name} is not a Cloud-Optimized GeoTIFF")
        wanted = overview_resampling(path.name)
        if wanted and has_overviews and tags.get("OVERVIEW_RESAMPLING") != wanted:
            raise SystemExit(f"stop: overviews of {path.name} are not made with {wanted}")


REQUIRED_RECORDS = ["predict_cpu.json", "change_stage.json", "patches_stage.json"]
STAGE1_RECORDS = ["before.json", "fetch.json"]  # only in a folder whose composites were made by the run


def recorded_outputs(folder):
    """sha256 of every output named in the stage records, checked against the files on disk; and the stage-1 records
    the folder does not have."""
    missing = [r for r in REQUIRED_RECORDS if not (folder / r).is_file()]
    if missing:
        raise SystemExit(f"stop: no record of {', '.join(missing)} in {folder}: run those stages first")
    if (folder / "predict_cuda.json").is_file():
        raise SystemExit(f"stop: {folder} has a GPU prediction; only CPU maps are released")
    outputs = {}
    absent = [r for r in STAGE1_RECORDS if not (folder / r).is_file()]
    for r in REQUIRED_RECORDS + [r for r in STAGE1_RECORDS if r not in absent]:
        outputs.update(json.loads((folder / r).read_text())["outputs"])
    for name, digest in outputs.items():
        path = folder / name
        if not path.is_file() or sha256(path) != digest:
            raise SystemExit(f"stop: {name} is not the file its stage recorded: run that stage again")
    models = json.loads((folder / "models.json").read_text())
    if models["device"] != "cpu" or models["torch_threads"] != 4:
        raise SystemExit("stop: the forest maps were not made on the CPU with 4 threads")
    return outputs, absent


def cpu_model():
    """CPU model name; on Linux platform.processor() is empty, so it is read from /proc/cpuinfo."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def github_run():
    run = {k: os.environ[k] for k in ["GITHUB_RUN_ID", "GITHUB_EVENT_NAME", "GITHUB_SHA"] if k in os.environ}
    if all(k in os.environ for k in ["GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"]):
        e = os.environ
        run["url"] = f"{e['GITHUB_SERVER_URL']}/{e['GITHUB_REPOSITORY']}/actions/runs/{e['GITHUB_RUN_ID']}"
    return run


def git_commit():
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        )
        return {"commit": head.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def versions():
    out = {"python": sys.version.split()[0], "gdal": rasterio.__gdal_version__}
    for name in ["numpy", "scipy", "torch", "rasterio", "pystac", "odc-stac", "segmentation-models-pytorch"]:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def summary_text(aoi, before, after, interval, gate, numbers):
    interval_line = f"{interval}-year interval, accuracy not measured."
    rows = [
        ("Region", aoi),
        (
            "Seasons",
            f"{before} ({' to '.join(seasons.dates(before))}) to {after} ({' to '.join(seasons.dates(after))})",
        ),
        ("Interval", f"{interval} year(s)"),
        ("Data-quality gate", gate),
        (
            "Mapped change, patches of at least 1 ha",
            f"{numbers['change']['ha']} ha in {numbers['change']['patches']} patches",
        ),
        ("Sensitivity map, patches of at least 0.5 ha", f"{numbers['change_05ha']['ha']} ha"),
    ]
    table = "\n".join(f"| {a} | {b} |" for a, b in rows)
    return (
        f"# Canopy change {aoi}, {before} to {after}\n\n{FRAMING} {interval_line}\n\n| | |\n|---|---|\n{table}\n\n"
        "Mapped areas are not loss estimates. Scores in the patches file are model scores, not calibrated"
        " probabilities.\n\n"
        f"{ACCURACY}\n"
    )


def main(aoi, before, after):
    folder = annual.work_dir(aoi, after)
    annual.check_pair(folder, aoi, before, after)
    prefix = f"{aoi}_{before}_{after}"
    recorded, absent = recorded_outputs(folder)
    release = folder / "release"
    if release.exists():  # always rebuilt from the work folder, so nothing old is left in it
        shutil.rmtree(release)
    release.mkdir()

    names = {
        "composite": f"{aoi}_{after}_composite.tif",
        "count": f"{aoi}_{after}_valid_count.tif",
        "prob_before": f"{aoi}_{before}_forest_prob.tif",
        "prob_after": f"{aoi}_{after}_forest_prob.tif",
        "change": f"{prefix}_change.tif",
        "change_05ha": f"{prefix}_change_05ha.tif",
        "patches": f"{prefix}_patches.geojson",
    }
    stage1 = {"composite", "count"}  # made by the fetch stage, so only checked when the folder has its record
    files = {}
    for key, name in names.items():
        src = folder / name
        if key == "count" and "fetch.json" in absent:
            continue  # a composite copied in by hand has no count layer
        if name not in recorded and not (key in stage1 and "fetch.json" in absent):
            raise SystemExit(f"stop: {name} is not an output of any stage record")
        shutil.copyfile(src, release / name)
        files[key] = release / name
    chips_on_disk = {f"chips/{p.name}" for p in (folder / "chips").glob("*.png")}
    if chips_on_disk != {n for n in recorded if n.startswith("chips/")}:
        raise SystemExit("stop: the chips folder is not what the patches stage made: run it again")
    files["chips"] = release / "chips.zip"
    zip_chips(folder / "chips", files["chips"])

    stac_files = write_stac(release, aoi, before, after, files)
    validate_stac(release / "catalog.json")
    check_cogs(release)

    numbers = read_json(folder / "change.json")
    gate = read_json(folder / "gate.json", {"status": "NOT_CHECKED"})["status"]
    interval = seasons.year(after) - seasons.year(before)
    (release / "summary.md").write_text(summary_text(aoi, before, after, interval, gate, numbers), encoding="utf-8")

    data_files = sorted([*files.values(), *stac_files, release / "summary.md"])
    manifest = {
        "aoi": aoi,
        "year": seasons.year(after),
        "before": {
            "season": before,
            "dates": seasons.dates(before),
            "source": read_json(folder / "before.json", {}).get("params", "not made in this folder"),
        },
        "after": {
            "season": after,
            "dates": seasons.dates(after),
            "estimate": read_json(folder / "estimate.json", "not made in this folder"),
            "download": read_json(folder / "download.json", "not made in this folder"),
        },
        "interval_years": interval,
        "gate": gate,
        "change_rule": {
            "p_before_min": C.P_BEFORE,
            "p_after_max": C.P_AFTER,
            "opening": "3x3",
            "connectivity": 8,
            "min_px": C.MIN_PX,
            "sensitivity_min_px": C.MIN_PX_SENS,
            "no_data": "pixels without all 6 bands in either composite: never change, value 255",
        },
        "change": numbers,
        "models": read_json(folder / "models.json"),
        "code": git_commit(),
        "image": os.environ.get("DEFMON_IMAGE", "none"),
        "versions": versions(),
        "machine": {"cpu": cpu_model(), "system": platform.system()},
        "github_run": github_run(),
        "files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in data_files},
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    (release / "run_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    sums = release / "SHA256SUMS"
    listed = sorted(p for p in release.iterdir() if p != sums)
    sums.write_text("".join(f"{sha256(p)}  {p.name}\n" for p in listed))
    print(f"release folder {release}: STAC valid, all .tif COG, SHA256SUMS sha256 {sha256(sums)}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: make_release.py <aoi> <before> <after>")
    main(*sys.argv[1:])
