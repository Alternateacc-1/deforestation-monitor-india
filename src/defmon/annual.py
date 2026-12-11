"""Work folders and stage records of the yearly run.

Every stage writes into WORK_DIR/<aoi>/<year>/ (WORK_DIR defaults to <root>/work), year = the year of the "after"
season. Each stage also writes <stage>.json with the sha256 of its inputs, its parameters and the sha256 of its
outputs. A re-run skips a stage whose record still matches, and redoes it otherwise. The quality gate, the drift
report and the release are always made again.
"""

import json
import os
import re
from pathlib import Path

import yaml

from defmon import bytecount, s2_items, seasons
from defmon.paths import ROOT
from defmon.predict import sha256

# the AOI settings and slugs come from the aois.yaml next to the code (DEFMON_ROOT may be a data folder with an
# older copy)
AOIS_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "aois.yaml"
SHARED_FROM = 2027  # first after season (Dec 2026-Jan 2027) with the shared layer, docs/PREREGISTRATION.md 2026-12-12


def work_dir(aoi: str, after: str) -> Path:
    """WORK_DIR/<aoi>/<year of the after season>, created if missing."""
    base = Path(os.environ.get("WORK_DIR") or ROOT / "work")
    folder = base / aoi / str(seasons.year(after))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def shared_layer(aoi: str, after: str) -> bool:
    """True for the runs that make the shared U-Net + LightGBM layer: Hasdeo, after season Dec 2026-Jan 2027 or later.

    A re-run of Dec 2025-Jan 2026 and every Singrauli run never get it.
    """
    return aoi == "hasdeo_large" and seasons.year(after) >= SHARED_FROM


def load_aoi(name: str) -> dict:
    """Settings of one AOI from the configs/aois.yaml next to the code (not under DEFMON_ROOT)."""
    with open(AOIS_CONFIG) as f:
        return yaml.safe_load(f)["aois"][name]


def read_estimate(folder: Path, aoi_name: str, season: str, aoi: dict) -> dict:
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


def require_item_check(folder: Path) -> None:
    """Stop unless the quality gate's item check passed for the estimate.json now in the folder (ITEMS_OK, or PASS
    after the full gate). Called before any download, so a year with too few items downloads nothing."""
    gate, record, est = folder / "gate.json", folder / "gate_stage.json", folder / "estimate.json"
    if not (gate.is_file() and record.is_file() and est.is_file()):
        raise SystemExit(f"stop: no item check in {folder}: run quality_gate.py with --items-only first")
    rec = json.loads(record.read_text())
    ok = (
        json.loads(gate.read_text())["status"] in ("ITEMS_OK", "PASS")
        and rec["outputs"].get("gate.json") == sha256(gate)
        and rec["inputs"].get("estimate.json") == sha256(est)
    )
    if not ok:
        raise SystemExit(f"stop: the quality gate's item check did not pass for the estimate.json in {folder}")


def check_pair(folder: Path, aoi: str, before: str, after: str) -> None:
    """Remember which season pair a folder is for, and refuse a different pair later."""
    seasons.year(before), seasons.year(after)  # format check
    if seasons.year(before) >= seasons.year(after):
        raise ValueError(f"before season {before} must be earlier than after season {after}")
    pair = {"aoi": aoi, "before": before, "after": after}
    path = folder / "pair.json"
    if path.is_file():
        old = json.loads(path.read_text())
        if old != pair:
            raise SystemExit(f"{folder} was made for {old}, not {pair}: use another WORK_DIR")
    else:
        path.write_text(json.dumps(pair, indent=1) + "\n")


def file_hashes(paths: dict[str, Path]) -> dict[str, str]:
    return {name: sha256(p) for name, p in sorted(paths.items())}


def up_to_date(record: Path, inputs: dict[str, Path], params: dict) -> bool:
    """True if `record` exists and its inputs, parameters and outputs still match the files on disk."""
    if not record.is_file():
        return False
    old = json.loads(record.read_text())
    if old["params"] != params or old["inputs"] != file_hashes(inputs):
        return False
    folder = record.parent
    for name, digest in old["outputs"].items():
        path = folder / name
        if not path.is_file() or sha256(path) != digest:
            return False
    return True


def write_record(record: Path, inputs: dict[str, Path], params: dict, outputs: list[Path]) -> None:
    """Write the stage record; outputs are files inside the record's folder (names kept relative to it)."""
    folder = record.parent
    out = {p.relative_to(folder).as_posix(): sha256(p) for p in sorted(outputs)}
    data = {"inputs": file_hashes(inputs), "params": params, "outputs": out}
    record.write_text(json.dumps(data, indent=1) + "\n")


def write_cog(path: Path, array, like: Path, nodata, overview_resampling: str) -> None:
    """Write a 1-band Cloud-Optimized GeoTIFF on the grid (CRS, transform) of the raster `like`.

    overview_resampling: "NEAREST" for classes (change, counts), "AVERAGE" for probabilities.
    """
    import rasterio

    with rasterio.open(like) as src:
        crs, transform = src.crs, src.transform
    profile = {
        "driver": "COG",
        "height": array.shape[0],
        "width": array.shape[1],
        "count": 1,
        "dtype": array.dtype,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": "DEFLATE",
        "overview_resampling": overview_resampling,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)


# published files can be downloaded without a login from this address + /<tag>/<file>
RELEASES_URL = "https://github.com/Alternateacc-1/deforestation-monitor-india/releases/download"


def slug(aoi: str) -> str:
    """Short name of an AOI in release tags, e.g. hasdeo for hasdeo_large."""
    with open(AOIS_CONFIG) as f:
        aois = yaml.safe_load(f)["aois"]
    slugs = [a["slug"] for a in aois.values() if "slug" in a]
    if len(slugs) != len(set(slugs)):
        raise ValueError("two AOIs in aois.yaml have the same slug")
    if aoi not in aois:
        raise ValueError(f"{aoi} is not an AOI in configs/aois.yaml")
    s = aois[aoi].get("slug")
    if not s or not re.fullmatch(r"[a-z][a-z0-9]*", s):
        raise ValueError(
            f"{aoi} has no slug of lowercase letters and digits in configs/aois.yaml, so it has no release tag"
            " (the slug is the short tag name, not the AOI name)"
        )
    return s


def release_tag(aoi: str, year: int, run: int = 1) -> str:
    """Tag of a yearly release: audit-<year>-<slug>; re-run 2, 3, ... gets -r2, -r3, ..."""
    if run < 1:
        raise ValueError(f"run must be 1 or more, got {run}")
    tag = f"audit-{year}-{slug(aoi)}"
    return tag if run == 1 else f"{tag}-r{run}"


def pilot_tag(aoi: str, year: int, run_id: str) -> str:
    """Tag of a pilot release: pilot-<year>-<slug>-<run_id>, run_id = the GitHub run id."""
    if not str(run_id).isdigit():
        raise ValueError(f"run_id must be the digits of a GitHub run id, got {run_id!r}")
    return f"pilot-{year}-{slug(aoi)}-{run_id}"
