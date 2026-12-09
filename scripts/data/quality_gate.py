"""Data-quality gate of the yearly run: is there enough good data in the new season for maps?

Usage: python scripts/data/quality_gate.py <aoi> <before> <after> [--items-only]
--items-only runs before any download: it counts the acquisition dates of the items in estimate.json. Too few gives
INSUFFICIENT_DATA (final, nothing is downloaded); enough gives ITEMS_OK, which only lets the downloads start.
Without it (both composites and the count layer in the work folder): the item check again, the grid of both
composites and of the count layer, the share of valid pixels in both composites and the share of pixels with enough
valid observations in the new composite. Result PASS or INSUFFICIENT_DATA in gate.json. A broken or missing input is
an ERROR: gate.json says why and the script exits with an error, so the run stops and nothing is published.
Thresholds come from configs/quality.yaml. Only the status, the item count and the names of failed checks are
printed; the shares are in gate.json.
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import rasterio
import yaml
from affine import Affine
from rasterio.crs import CRS

from defmon import annual, s2_items
from defmon.predict import FILE_BANDS, sha256

# next to the code, not under DEFMON_ROOT (which may point at a data folder), like the release hash lists
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "quality.yaml"
KEYS = ["max_cloud_pct", "min_items", "min_obs", "min_obs_pct", "min_valid_pct"]
GRID_TOLERANCE = 1e-6  # metres, for each transform coefficient: float noise only, any real shift is far larger


class GateError(Exception):
    """A broken or missing input: the run must stop. Never reported as a lack of data."""


def load_config():
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    if sorted(cfg) != KEYS:
        raise GateError(f"{CONFIG.name} must have exactly the keys {KEYS}")
    return cfg


def at_least(n_ok, n_total, pct):
    """True if n_ok is at least pct % of n_total, computed with fractions so exactly pct % passes."""
    return 100 * n_ok >= Fraction(str(pct)) * n_total


def item_check(est, cfg):
    """Acquisition dates among the estimated items. Every item must be below the cloud limit, and the estimate, the
    search code and quality.yaml must use the same limit."""
    limit = cfg["max_cloud_pct"]
    if est.get("max_cloud_pct") != limit or s2_items.MAX_CLOUD != limit:
        raise GateError("the cloud limit of estimate.json, of the STAC search and of quality.yaml differ")
    for it in est["items"]:
        cloud = it.get("cloud_cover")
        if cloud is None or not cloud < limit:
            raise GateError(f"item {it['id']} has no cloud cover or one at or above the limit")
    # the fetch merges the items of one solar day into one scene; these tiles are passed at about 05:20 UTC, so the
    # UTC date is that day
    dates = {it["datetime"][:10] for it in est["items"]}
    return {
        "items": len(est["items"]),
        "dates": len(dates),
        "min_dates": cfg["min_items"],
        "ok": len(dates) >= cfg["min_items"],
    }


def check_grid(path, grid):
    """Stop unless the raster has exactly the AOI's pixel grid."""
    want = Affine(grid["res"], 0, grid["left"], 0, -grid["res"], grid["top"])
    with rasterio.open(path) as src:
        same = (
            src.crs is not None
            and src.crs == CRS.from_string(grid["crs"])
            and (src.height, src.width) == (grid["height"], grid["width"])
            and src.transform.almost_equals(want, GRID_TOLERANCE)
        )
    if not same:
        raise GateError(f"the grid of {path.name} is not the grid of aois.yaml")


def valid_check(path, cfg):
    """Share of grid pixels with all 6 bands valid (not NaN)."""
    with rasterio.open(path) as src:
        if list(src.descriptions) != FILE_BANDS:
            raise GateError(f"{path.name} does not have the 6 bands {FILE_BANDS}")
        bands = src.read()
    valid = ~np.isnan(bands).any(axis=0)
    n_ok, n = int(valid.sum()), int(valid.size)
    return {
        "valid_px": n_ok,
        "grid_px": n,
        "min_pct": cfg["min_valid_pct"],
        "ok": at_least(n_ok, n, cfg["min_valid_pct"]),
    }


def observation_check(path, cfg):
    """Share of grid pixels with at least min_obs valid observations."""
    with rasterio.open(path) as src:
        count = src.read(1)
    n_ok, n = int((count >= cfg["min_obs"]).sum()), int(count.size)
    return {
        "enough_obs_px": n_ok,
        "grid_px": n,
        "min_obs": cfg["min_obs"],
        "min_pct": cfg["min_obs_pct"],
        "ok": at_least(n_ok, n, cfg["min_obs_pct"]),
    }


def run_gate(folder, aoi_name, before, after, aoi, cfg, items_only):
    """(status, checks, input files). Raises GateError for a broken input; all of those come before any data check
    can say INSUFFICIENT_DATA."""
    if "grid" not in aoi:
        raise GateError(f"{aoi_name} has no pixel grid in aois.yaml; the yearly run needs one")
    try:
        est = annual.read_estimate(folder, aoi_name, after, aoi)
    except SystemExit as e:  # read_estimate stops with a message; here it becomes the gate's ERROR
        raise GateError(str(e.code)) from None
    choice = folder / "before_choice.json"
    if not choice.is_file():
        raise GateError(f"before_choice.json not found in {folder}: choose the before composite first")
    if json.loads(choice.read_text()).get("season") != before:
        raise GateError(f"before_choice.json is not for the before season {before}")
    inputs = {"estimate.json": folder / "estimate.json", "before_choice.json": choice, "quality.yaml": CONFIG}
    checks = {"items": item_check(est, cfg)}
    if not checks["items"]["ok"]:
        if not items_only:  # the downloads ran only after this check passed, so the estimate has changed since
            raise GateError("the item check of estimate.json no longer passes; it passed before the downloads")
        for name in ["grid", "valid_pixels_before", "valid_pixels_after", "observations_after"]:
            checks[name] = "not run: nothing downloaded"
        return "INSUFFICIENT_DATA", checks, inputs
    if items_only:
        return "ITEMS_OK", checks, inputs

    files = {
        "before": folder / f"{aoi_name}_{before}_composite.tif",
        "after": folder / f"{aoi_name}_{after}_composite.tif",
        "count": folder / f"{aoi_name}_{after}_valid_count.tif",
    }
    for path in files.values():
        if not path.is_file():
            raise GateError(f"{path.name} not found in {folder}")
        check_grid(path, aoi["grid"])
    checks["grid"] = {"ok": True}
    checks["valid_pixels_before"] = valid_check(files["before"], cfg)
    if not checks["valid_pixels_before"]["ok"]:  # a published composite, so not this season's lack of data
        raise GateError(f"the published before composite {files['before'].name} fails the valid-pixel check")
    checks["valid_pixels_after"] = valid_check(files["after"], cfg)
    checks["observations_after"] = observation_check(files["count"], cfg)
    inputs.update({p.name: p for p in files.values()})
    ok = all(c["ok"] for c in checks.values())
    return ("PASS" if ok else "INSUFFICIENT_DATA"), checks, inputs


def main(aoi_name, before, after, items_only=False):
    folder = annual.work_dir(aoi_name, after)
    out, record = folder / "gate.json", folder / "gate_stage.json"
    out.unlink(missing_ok=True)  # a crash must never leave an older status behind
    record.unlink(missing_ok=True)
    report = {"aoi": aoi_name, "before": before, "after": after, "items_only": items_only}
    try:
        try:
            annual.check_pair(folder, aoi_name, before, after)
        except SystemExit as e:
            raise GateError(str(e.code)) from None
        except ValueError as e:
            raise GateError(str(e)) from None
        try:
            aoi = annual.load_aoi(aoi_name)
        except KeyError:
            raise GateError(f"{aoi_name} is not in aois.yaml") from None
        cfg = load_config()
        status, checks, inputs = run_gate(folder, aoi_name, before, after, aoi, cfg, items_only)
    except GateError as e:
        out.write_text(json.dumps({**report, "status": "ERROR", "reason": str(e)}, indent=1) + "\n")
        raise SystemExit(f"gate: ERROR: {e}") from None
    failed = [name for name, c in checks.items() if isinstance(c, dict) and not c["ok"]]
    report.update(status=status, failed=failed, checks=checks, thresholds=cfg, config_sha256=sha256(CONFIG))
    out.write_text(json.dumps(report, indent=1) + "\n")
    annual.write_record(record, inputs, {"items_only": items_only}, [out])
    items = checks["items"]
    print(f"gate items: {items['items']} items on {items['dates']} dates (at least {items['min_dates']} dates needed)")
    print(f"gate: {status}" + (f" (failed: {', '.join(failed)})" if failed else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="data-quality gate of the yearly run", allow_abbrev=False)
    parser.add_argument("aoi")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--items-only", action="store_true", help="only the item check, before any download")
    args = parser.parse_args()
    main(args.aoi, args.before, args.after, args.items_only)
