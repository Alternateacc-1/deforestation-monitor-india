"""Collect the files of a yearly run into WORK_DIR/<aoi>/<year>/release/, the folder a release is made from.

Usage: python scripts/data/make_release.py <aoi> <before> <after>
The quality gate's result (gate.json) decides what is released; any status other than PASS or INSUFFICIENT_DATA
stops the stage.
PASS: the rasters (all Cloud-Optimized GeoTIFFs: the new composite for next year's run, its valid-observation count,
both forest probability maps, the 1 ha and 0.5 ha change maps, and for Hasdeo from Dec 2026-Jan 2027 the shared
U-Net + LightGBM map), the patches GeoJSON, the chips (as chips.zip,
because release files cannot sit in folders), the gate and drift reports, a flat static STAC catalog,
run_manifest.json, summary.md and SHA256SUMS. The STAC catalog is validated with the schema copies inside pystac
(no download) and every .tif must have the COG layout, else the stage stops.
INSUFFICIENT_DATA: only the gate and drift reports, run_manifest.json, summary.md and SHA256SUMS; no raster and no
composite, so a published composite has always passed the gate.
summary.md holds the pre-registered accuracy statements of the region; notes.md (in the work folder, not a release
file) holds the subtitle and the statements without any number of this run, for the release notes. A dry run
(dry_run.json in the work folder) says so in the first line of both and in run_manifest.json.
Only files made by the stages of this folder are released: every stage record the path needs must exist, every
output it lists must still have its sha256, and every input it read must still be the same file (work folder files,
models-v2 files, configs/quality.yaml). The maps must come from the CPU with 4 threads. Only the sha256 of SHA256SUMS
is printed.
"""

import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import re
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
from defmon import predict as P
from defmon.predict import read_hash_list, sha256

REPO = Path(__file__).resolve().parents[2]  # the code, for the git commit
FRAMING = "Detected canopy change with stated uncertainty."
QUALITY_CONFIG = REPO / "configs" / "quality.yaml"  # the gate's thresholds, next to the code
LICENCE = "CC-BY-4.0"
DRY_LINE = "Dry run on synthetic inputs: not a result."

# Accuracy statements, word for word as pre-registered (docs/PREREGISTRATION.md, 2026-12-10). Only the fields in
# {braces} are filled, from the files of the run.
HASDEO_CHANGE = (
    "Phase-1 check (Hasdeo, Dec 2022-Jan 2023 to Dec 2024-Jan 2025, 2-year interval, U-Net out-of-fold 1 ha change"
    " map, 80 stratified points, one labeller): 14 of 26 decided mapped-change points were loss (user's accuracy"
    " 53.8%, 95% CI 34.3-73.4; likely optimistic). Estimated loss 127.3 ha (95% CI 81.1-173.5) against 236.5 ha"
    " mapped. Omission was not measurable. The maps shown use models trained on all Hasdeo labels of Dec 2022-Jan"
    " 2023 and Dec 2024-Jan 2025, and a {n}-year interval. Their accuracy has not been measured. Mapped areas are not"
    " loss estimates."
)
HASDEO_TRAINING = "Training seasons: before ({before}) {before_was} a training season; after ({after}) {after_was}."
HASDEO_FOREST = (
    "The models were trained on Hasdeo labels of Dec 2022-Jan 2023 and Dec 2024-Jan 2025. No accuracy has been"
    " measured for these season maps; a season that was a training season (see above) is in-sample."
)
SINGRAULI_CHANGE = (
    "Not validated: no accuracy has been measured for any Singrauli change map. Mapped areas are not loss estimates."
)
SINGRAULI_TRAINING = "The models were trained on Hasdeo labels only; no Singrauli imagery was in the training data."
SINGRAULI_FOREST = (
    "Forest = model score above 0.5. Deployed U-Net overall accuracy 86.2% (SE 4.1) on 100 reference points (74"
    " decided), measured on the Phase-1 map of Dec 2024-Jan 2025 only (one labeller, Esri view + Sentinel-2 chips)."
    " Other seasons: not measured."
)
LONGER_INTERVAL = (
    "{between} had insufficient data ({tags}), so this map compares {before} with {after}, a {n}-year interval. The"
    " Phase-1 2-year result was for out-of-fold maps of another pair; it does not describe this map."
)
NO_PATCHES = "No change patch of at least 1 ha was mapped for this pair."
INSUFFICIENT = (
    "No maps are published for this season: the data-quality gate found too little usable Sentinel-2 data"
    " (gate.json lists the checks). The next yearly run uses the last published composite as its before"
    " composite, so its interval is longer than one year."
)
# The validation line and the shared-layer statement are filled from the scorer's printed output (validation_line(),
# shared_line()). A Hasdeo run from 2028 on stops until the lines of the 2027 re-test are written (see statements()).
VALIDATION_DONE = (
    "Hasdeo validation of the Dec 2024-Jan 2025 -> Dec 2025-Jan 2026 map (models-v2, 1-year interval, 80 stratified"
    " points, one labeller, blind to the map): user's accuracy {x}% (95% CI {a}-{b}); estimated loss {y} ha (95% CI"
    " {c}-{d}) against {z} ha mapped. Measured for that map only."
)
# the scorer's printed output of the Hasdeo validation (scored once), kept byte-exact; a changed file stops the run
VALIDATION_SCORE = REPO / "reference" / "hasdeo_large_dj2025_dj2026_9b_draw1_score.txt"
VALIDATION_SCORE_SHA256 = "92c8054223e4d5bd00f36f5a9ec78906470208c647b0cd726616bf699cae70e2"
# the two lines the validation line takes its numbers from
UA_HEADER = "2) User's accuracy of the U-Net change map (1a + 1b)"
UA_LINE = r"   ([0-9.]+)% \(95% CI ([0-9.]+)-([0-9.]+)\)"
AREA_LINE = r"   estimated loss ([0-9.]+) ha \(95% CI ([0-9.]+)-([0-9.]+)\) against ([0-9.]+) ha mapped"
VALIDATION_NOT_DONE = "A planned validation of the Dec 2025-Jan 2026 map was not done: {reason}."
SHARED_LAYER = (
    "Shown because a test pre-registered on 2026-12-10 supported it: on the Hasdeo Dec 2024-Jan 2025 -> Dec"
    " 2025-Jan 2026 map of models-v2 (one labeller), {k} of {n} decided points where both models map change were loss"
    " ({x}%, 95% Wilson {a}-{b}), against {k'} of {n'} where only the U-Net does (Fisher one-sided p = {p}). Measured"
    " for that map only. The 53.8% above does not describe this layer."
)
SHARED_LABEL = "Shared layer (both models): "  # before the statement in the summary and the notes
SHARED_ROW = "Change shown by both models (U-Net and LightGBM 1 ha maps)"  # summary table
# the four lines the shared-layer statement takes its numbers from
VERDICT_LINE = "   verdict: supported"
BOTH_LINE = (
    r"   1a: ([0-9]+) of ([0-9]+) decided points loss"
    r" \(([0-9.]+)%, 95% Wilson ([0-9.]+)-([0-9.]+)\); undecided [0-9]+"
)
UNET_ONLY_LINE = (
    r"   1b: ([0-9]+) of ([0-9]+) decided points loss"
    r" \([0-9.]+%, 95% Wilson [0-9.]+-[0-9.]+\); undecided [0-9]+"
)
FISHER_LINE = r"   difference in loss share \(1a - 1b\): [0-9.]+ points; Fisher one-sided p = ([0-9.]+)"
# training seasons belong to the models release (model card); a new release brings its own list and statements
TRAINING_SEASONS = {"models-v2": ["dj2023", "dj2025"]}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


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
        "valid_count": (files["count"], cog, f"valid observations per pixel {after}"),
    }
    cat.add_item(stac_item(f"{aoi}_{after}", [after], after_assets, files["composite"]))
    before_assets = {"forest_prob": (files["prob_before"], cog, f"U-Net forest score {before}")}
    cat.add_item(stac_item(f"{aoi}_{before}", [before], before_assets, files["prob_before"]))
    change_assets = {
        "change": (files["change"], cog, "canopy change, 1 ha patches (1 change, 0 none, 255 no data)"),
        "change_05ha": (files["change_05ha"], cog, "canopy change, 0.5 ha patches (sensitivity only)"),
        "patches": (files["patches"], pystac.MediaType.GEOJSON, "change patches (EPSG:4326)"),
        "chips": (files["chips"], "application/zip", "before / after image chips per patch (PNG)"),
    }
    if "shared" in files:
        title = (
            "canopy change where the U-Net and LightGBM 1 ha change maps both show change"
            " (1 both, 0 not both, 255 no data)"
        )
        change_assets["shared_change"] = (files["shared"], cog, title)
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


PASS_RECORDS = [
    "before.json",
    "fetch.json",
    "gate_stage.json",
    "predict_cpu.json",
    "change_stage.json",
    "patches_stage.json",
    "drift_stage.json",
]
INSUFFICIENT_RECORDS = ["gate_stage.json", "drift_stage.json"]  # + before.json, fetch.json if a composite was made
INSUFFICIENT_FILES = {"gate.json", "drift.json", "drift.md", "run_manifest.json", "summary.md", "SHA256SUMS"}


def same_input(folder, name, digest, models):
    """True if an input a stage read is still that file: in the work folder, a models-v2 file or the gate config."""
    if (folder / name).is_file():
        return sha256(folder / name) == digest
    if name in models:
        return models[name] == digest
    if name == QUALITY_CONFIG.name:
        return sha256(QUALITY_CONFIG) == digest
    return False


def check_records(folder, records):
    """sha256 of every output named in the stage records, after checking that each record exists, each output is
    still on disk with its sha256 and each input is still the file the stage read."""
    missing = [r for r in records if not (folder / r).is_file()]
    if missing:
        raise SystemExit(f"stop: no record of {', '.join(missing)} in {folder}: run those stages first")
    models = read_hash_list(P.HASH_FILE)
    outputs = {}
    for r in records:
        rec = json.loads((folder / r).read_text())
        for name, digest in rec["outputs"].items():
            path = folder / name
            if not path.is_file() or sha256(path) != digest:
                raise SystemExit(f"stop: {name} is not the file its stage recorded: run that stage again")
        for name, digest in rec["inputs"].items():
            if not same_input(folder, name, digest, models):
                raise SystemExit(f"stop: {name}, read by the stage of {r}, has changed since: run that stage again")
        outputs.update(rec["outputs"])
    return outputs


def read_gate(folder, aoi, before, after):
    """gate.json, which must be a final result for this folder's season pair."""
    gate = read_json(folder / "gate.json")
    if gate is None:
        raise SystemExit(f"stop: no gate.json in {folder}: run quality_gate.py first")
    if (gate.get("aoi"), gate.get("before"), gate.get("after")) != (aoi, before, after):
        raise SystemExit("stop: gate.json was made for another season pair")
    if gate.get("status") not in ("PASS", "INSUFFICIENT_DATA"):
        raise SystemExit(f"stop: gate status {gate.get('status')}: only PASS or INSUFFICIENT_DATA runs are released")
    return gate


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


def is_dry(folder):
    """True for a dry run: make_dry_inputs.py left dry_run.json in the folder."""
    return (folder / "dry_run.json").is_file()


def git_commit():
    """Commit of the code. The image has no git, so in a container the workflow passes the commit and the state of
    the checkout from the host (DEFMON_GIT_COMMIT, DEFMON_GIT_DIRTY = true / false)."""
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
        commit, dirty = os.environ.get("DEFMON_GIT_COMMIT"), os.environ.get("DEFMON_GIT_DIRTY")
        if commit and dirty in ("true", "false"):
            return {"commit": commit, "dirty": dirty == "true", "source": "host (no git in the container)"}
        return {"commit": "unknown", "dirty": None}


def versions():
    out = {"python": sys.version.split()[0], "gdal": rasterio.__gdal_version__}
    packages = ["numpy", "scipy", "torch", "lightgbm", "rasterio", "pystac", "odc-stac", "segmentation-models-pytorch"]
    for name in packages:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def season_label(season):
    """Dates of a season key in words, e.g. dj2025 -> Dec 2024-Jan 2025."""
    start, end = (dt.date.fromisoformat(d) for d in seasons.dates(season))
    return f"{MONTHS[start.month - 1]} {start.year}-{MONTHS[end.month - 1]} {end.year}"


def score_lines():
    """Lines of the scorer's printed output, after checking it is the scored file."""
    data = VALIDATION_SCORE.read_bytes()
    if hashlib.sha256(data).hexdigest() != VALIDATION_SCORE_SHA256:
        raise SystemExit(f"stop: {VALIDATION_SCORE.name} is not the scored file")
    return data.decode("ascii").splitlines()


def one_line(pattern, lines):
    """The match of the one line that fully matches `pattern`; stops if there is none or more than one."""
    found = [m for m in (re.fullmatch(pattern, line) for line in lines) if m]
    if len(found) != 1:
        raise SystemExit(f"stop: {VALIDATION_SCORE.name} does not have exactly one line like {pattern!r}")
    return found[0]


def shared_line():
    """The pre-registered shared-layer statement, with the numbers exactly as the scorer printed them."""
    lines = score_lines()
    if lines.count(VERDICT_LINE) != 1:  # the layer is shown only after a "supported" result
        raise SystemExit(f"stop: {VALIDATION_SCORE.name} does not say {VERDICT_LINE.strip()!r}")
    k, n, x, a, b = one_line(BOTH_LINE, lines).groups()
    k2, n2 = one_line(UNET_ONLY_LINE, lines).groups()
    p = one_line(FISHER_LINE, lines)[1]
    # "k'" and "n'" are field names of the pre-registered text, so the fields are given as a dict
    return SHARED_LAYER.format_map({"k": k, "n": n, "x": x, "a": a, "b": b, "k'": k2, "n'": n2, "p": p})


def validation_line():
    """The pre-registered validation line, with the numbers exactly as the scorer printed them."""
    lines = score_lines()
    ua = re.fullmatch(UA_LINE, lines[lines.index(UA_HEADER) + 1])  # the line under its header
    area = [re.fullmatch(AREA_LINE, line) for line in lines]
    area = [m for m in area if m]
    if ua is None or len(area) != 1:
        raise SystemExit(f"stop: {VALIDATION_SCORE.name} does not have the expected accuracy and area lines")
    x, a, b = ua.groups()
    y, c, d, z = area[0].groups()
    return VALIDATION_DONE.format(x=x, a=a, b=b, y=y, c=c, d=d, z=z)


def hasdeo_change(interval, after):
    """The Phase-1 check, then the validation line for every Hasdeo map from Dec 2026-Jan 2027 on."""
    lines = [HASDEO_CHANGE.format(n=interval)]
    if seasons.year(after) >= 2027:
        lines.append(validation_line())
    return lines


def statements(aoi, before, after, skipped, models_release):
    """(first line, change-layer statements, forest-layer statement) for this region and season pair."""
    interval = seasons.year(after) - seasons.year(before)
    between = [seasons.key(y) for y in range(seasons.year(before) + 1, seasons.year(after))]
    if sorted(s["season"] for s in skipped) != between:  # the walk records every year it stepped over
        raise SystemExit("stop: before_choice.json does not list the seasons between before and after")
    if models_release not in TRAINING_SEASONS:
        raise SystemExit(f"stop: no accuracy statements are written down for {models_release}")
    longer = []
    if interval > 1:
        older_first = list(reversed(skipped))
        fields = {
            "between": " and ".join(season_label(s["season"]) for s in older_first),
            "tags": ", ".join(s["tag"] for s in older_first),
            "before": season_label(before),
            "after": season_label(after),
            "n": interval,
        }
        longer = [LONGER_INTERVAL.format(**fields)]
    if aoi == "hasdeo_large":
        check_not_waiting(aoi, after)
        trained = TRAINING_SEASONS[models_release]
        was = {s: "was" if s in trained else "was not" for s in [before, after]}
        training = HASDEO_TRAINING.format(
            before=season_label(before), before_was=was[before], after=season_label(after), after_was=was[after]
        )
        first = f"{interval}-year interval, accuracy not measured."
        return first, [*hasdeo_change(interval, after), training, *longer], HASDEO_FOREST
    if aoi == "singrauli":
        first = f"{interval}-year interval, not validated."
        return first, [SINGRAULI_CHANGE, SINGRAULI_TRAINING, *longer], SINGRAULI_FOREST
    raise SystemExit(f"stop: no accuracy statements are written down for {aoi}")


def check_not_waiting(aoi, after):
    """Stop a Hasdeo run from Dec 2027-Jan 2028 on, with or without maps: the 2027 re-test lines are not written yet."""
    if aoi == "hasdeo_large" and seasons.year(after) >= 2028:
        raise SystemExit("stop: from 2028 the Hasdeo runs wait for the 2027 re-test lines (not written yet)")


def notes_text(dry, lines):
    """Release notes: the subtitle and the statements, never a number of this run."""
    return (f"{DRY_LINE}\n\n" if dry else "") + "\n\n".join([FRAMING, *lines]) + "\n"


def summary_text(aoi, before, after, interval, gate, numbers, said, dry, shared=None):
    """shared: None, or (area in ha, labelled statement) of the shared layer."""
    first, change_lines, forest_line = said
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
    if shared:
        rows.insert(5, (SHARED_ROW, f"{shared[0]} ha"))  # after the 1 ha row
    table = "\n".join(f"| {a} | {b} |" for a, b in rows)
    no_patches = f"{NO_PATCHES}\n\n" if numbers["change"]["patches"] == 0 else ""
    shared_part = f"\n\n{shared[1]}" if shared else ""
    return (
        (f"{DRY_LINE}\n\n" if dry else "")
        + f"# Canopy change {aoi}, {before} to {after}\n\n{FRAMING} {first}\n\n| | |\n|---|---|\n{table}\n\n"
        + no_patches
        + "Scores in the patches file are model scores, not calibrated probabilities.\n\n"
        + "## Accuracy\n\n"
        + "Change layer: "
        + " ".join(change_lines)
        + shared_part
        + f"\n\nForest layer: {forest_line}\n"
    )


def insufficient_summary(aoi, after, gate, dry):
    rows = [
        ("Region", aoi),
        ("Season", f"{after} ({' to '.join(seasons.dates(after))})"),
        ("Data-quality gate", f"INSUFFICIENT_DATA (failed: {', '.join(gate['failed'])})"),
    ]
    table = "\n".join(f"| {a} | {b} |" for a, b in rows)
    return (
        (f"{DRY_LINE}\n\n" if dry else "")
        + f"# Canopy change {aoi}, {after}: insufficient data\n\n{FRAMING}\n\n| | |\n|---|---|\n{table}\n\n"
        + f"{INSUFFICIENT}\n"
    )


def common_manifest(aoi, before, after, folder, gate, files):
    """The parts of run_manifest.json both kinds of release have."""
    return {
        "aoi": aoi,
        "dry_run": is_dry(folder),
        "release_tag": os.environ.get("RELEASE_TAG", "none"),
        "year": seasons.year(after),
        "before": {
            "season": before,
            "dates": seasons.dates(before),
            "source": read_json(folder / "before_choice.json", "not recorded"),
        },
        "after": {
            "season": after,
            "dates": seasons.dates(after),
            "estimate": read_json(folder / "estimate.json"),
            "download": read_json(folder / "download.json", "nothing downloaded"),
        },
        "interval_years": seasons.year(after) - seasons.year(before),
        "gate": gate["status"],
        "gate_failed": gate["failed"],
        "quality_config_sha256": gate["config_sha256"],
        "code": git_commit(),
        "image": os.environ.get("DEFMON_IMAGE", "none"),
        "versions": versions(),
        "machine": {"cpu": cpu_model(), "system": platform.system()},
        "github_run": github_run(),
        "files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files},
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def write_sums(release):
    sums = release / "SHA256SUMS"
    listed = sorted(p for p in release.iterdir() if p != sums)
    sums.write_text("".join(f"{sha256(p)}  {p.name}\n" for p in listed))
    return sums


def release_insufficient(aoi, before, after, folder, release, gate):
    """Release of a year with too little data: the gate and drift reports, no maps."""
    downloaded = isinstance(gate["checks"]["valid_pixels_after"], dict)
    if not (folder / "estimate.json").is_file():
        raise SystemExit(f"stop: no estimate.json in {folder}")
    check_records(folder, INSUFFICIENT_RECORDS + (["before.json", "fetch.json"] if downloaded else []))
    reports = []
    for name in ["gate.json", "drift.json", "drift.md"]:
        shutil.copyfile(folder / name, release / name)
        reports.append(release / name)
    dry = is_dry(folder)
    (release / "summary.md").write_text(insufficient_summary(aoi, after, gate, dry), encoding="utf-8")
    (folder / "notes.md").write_text(notes_text(dry, [INSUFFICIENT]), encoding="utf-8")
    manifest = common_manifest(aoi, before, after, folder, gate, sorted([*reports, release / "summary.md"]))
    (release / "run_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    sums = write_sums(release)
    if {p.name for p in release.iterdir()} != INSUFFICIENT_FILES:  # never a raster, chip or catalog
        raise SystemExit("stop: an insufficient-data release may hold only the reports, manifest and summary")
    return sums


def main(aoi, before, after):
    folder = annual.work_dir(aoi, after)
    annual.check_pair(folder, aoi, before, after)
    check_not_waiting(aoi, after)  # before the gate, so an INSUFFICIENT_DATA run stops too
    shared = annual.shared_layer(aoi, after)
    if not shared and (folder / "shared_stage.json").is_file():
        raise SystemExit(f"stop: {folder} has a shared layer, which this run does not get")
    gate = read_gate(folder, aoi, before, after)
    release = folder / "release"
    if release.exists():  # always rebuilt from the work folder, so nothing old is left in it
        shutil.rmtree(release)
    release.mkdir()
    if gate["status"] == "INSUFFICIENT_DATA":
        sums = release_insufficient(aoi, before, after, folder, release, gate)
        print(f"release folder {release} (insufficient data): SHA256SUMS sha256 {sha256(sums)}")
        return

    recorded = check_records(folder, PASS_RECORDS + (["shared_stage.json"] if shared else []))
    models = json.loads((folder / "models.json").read_text())
    if (folder / "predict_cuda.json").is_file():
        raise SystemExit(f"stop: {folder} has a GPU prediction; only CPU maps are released")
    if models["device"] != "cpu" or models["torch_threads"] != 4:
        raise SystemExit("stop: the forest maps were not made on the CPU with 4 threads")
    # the statements first, so a region or models release without written statements stops before any copying
    said = statements(aoi, before, after, read_json(folder / "before_choice.json")["skipped"], models["release"])
    shared_said = SHARED_LABEL + shared_line() if shared else None
    dry = is_dry(folder)

    prefix = f"{aoi}_{before}_{after}"
    names = {
        "composite": f"{aoi}_{after}_composite.tif",
        "count": f"{aoi}_{after}_valid_count.tif",
        "prob_before": f"{aoi}_{before}_forest_prob.tif",
        "prob_after": f"{aoi}_{after}_forest_prob.tif",
        "change": f"{prefix}_change.tif",
        "change_05ha": f"{prefix}_change_05ha.tif",
        "patches": f"{prefix}_patches.geojson",
        "gate": "gate.json",
        "drift": "drift.json",
        "drift_md": "drift.md",
    }
    if shared:
        names["shared"] = f"{prefix}_shared_change.tif"  # the LightGBM change map stays in the work folder
    files = {}
    for key, name in names.items():
        if name not in recorded:
            raise SystemExit(f"stop: {name} is not an output of any stage record")
        shutil.copyfile(folder / name, release / name)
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
    shared_numbers = read_json(folder / "shared.json") if shared else None
    interval = seasons.year(after) - seasons.year(before)
    in_summary = (shared_numbers["ha"], shared_said) if shared else None
    (release / "summary.md").write_text(
        summary_text(aoi, before, after, interval, gate["status"], numbers, said, dry, in_summary), encoding="utf-8"
    )
    note_lines = [*said[1], shared_said, said[2]] if shared else [*said[1], said[2]]
    (folder / "notes.md").write_text(notes_text(dry, note_lines), encoding="utf-8")
    data_files = sorted([*files.values(), *stac_files, release / "summary.md"])
    manifest = common_manifest(aoi, before, after, folder, gate, data_files)
    manifest["before"]["source"] = read_json(folder / "before.json")["params"]
    manifest["change_rule"] = {
        "p_before_min": C.P_BEFORE,
        "p_after_max": C.P_AFTER,
        "opening": "3x3",
        "connectivity": 8,
        "min_px": C.MIN_PX,
        "sensitivity_min_px": C.MIN_PX_SENS,
        "no_data": "pixels without all 6 bands in either composite: never change, value 255",
    }
    manifest["change"] = numbers
    manifest["models"] = models
    if shared:
        rec = read_json(folder / "shared_stage.json")
        lgbm_map = f"{prefix}_lgbm_change.tif"
        manifest["shared_layer"] = {
            "file": names["shared"],
            "px": shared_numbers["px"],
            "ha": shared_numbers["ha"],
            "lgbm_model": {"lgbm_all_v2.txt": rec["inputs"]["lgbm_all_v2.txt"]},
            "lightgbm": rec["params"]["lightgbm"],
            "lgbm_change_map_not_released": {lgbm_map: rec["outputs"][lgbm_map]},
            "lgbm_parity": shared_numbers["lgbm_parity"],
            "parity_max_abs": shared_numbers["parity_max_abs"],
        }
    (release / "run_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    sums = write_sums(release)
    print(f"release folder {release}: STAC valid, all .tif COG, SHA256SUMS sha256 {sha256(sums)}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: make_release.py <aoi> <before> <after>")
    main(*sys.argv[1:])
