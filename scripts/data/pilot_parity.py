"""Compare a laptop run of a season pair with the runner's run of the same pair, by numbers only.

Usage:
  python scripts/data/pilot_parity.py items <laptop estimate.json> <runner run_manifest.json>
  python scripts/data/pilot_parity.py maps <laptop folder> <laptop GPU folder> <runner folder> <numbers.json>

items: before the laptop downloads anything, its search must give the runner's items with every recorded field equal.
maps: <laptop folder> is the laptop's WORK_DIR/<aoi>/<year> (CPU run, with release/), <laptop GPU folder> the one with
the GPU forest scores, <runner folder> holds the runner's release files. Same code commit, same items, same models,
the same older composite (sha256), the new composite and valid-count layer equal pixel for pixel, the same gate
status; then the forest scores (laptop CPU and GPU vs runner CPU) and the change maps (laptop CPU vs runner CPU) are
compared with the tolerances written down before the pilot (docs/PREREGISTRATION.md), each map on its own. If an
input check fails (the gate not PASS included: then there are no maps), the maps are not compared and the result is
fail.
Every check prints one line "<name>: pass" or "<name>: fail" and nothing else; the measured values go to
numbers.json, which is not opened until the validation labels are committed. Exit code 1 if any check fails.
"""

import json
import sys
from pathlib import Path

import numpy as np
import rasterio

from defmon.predict import sha256

CPU_MAX = 1e-4  # laptop CPU vs runner CPU, max |difference| of the forest scores
GPU_MEAN = 0.001  # laptop GPU vs runner CPU, mean |difference|
# laptop GPU vs runner CPU: at most 1 in 1000 compared pixels on another side of a threshold
# change maps: at most 1 differing pixel per 1000 change pixels of the runner


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def by_id(items):
    return sorted(items, key=lambda i: i["id"])


def same_items(a, b):
    """Equal item lists: the same ids with every recorded field equal."""
    return by_id(a) == by_id(b)


def read(path):
    with rasterio.open(path) as src:
        grid = (src.crs.to_string(), tuple(src.transform), src.width, src.height, src.count, src.dtypes)
        return src.read(), grid


def same_pixels(a_path, b_path):
    """Equal decoded pixels (missing equal to missing) on the same grid, band count and data type."""
    (a, grid_a), (b, grid_b) = read(a_path), read(b_path)
    if grid_a != grid_b:
        return False
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))


def scores_cpu(laptop, runner):
    """Same missing pixels; max |difference| over the others <= CPU_MAX."""
    a, b = laptop.astype("float64"), runner.astype("float64")
    same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    both = ~np.isnan(a) & ~np.isnan(b)
    n = int(both.sum())
    biggest = float(np.abs(a[both] - b[both]).max()) if n else None
    ok = same_nan and n > 0 and biggest <= CPU_MAX
    return ok, {"same_missing": same_nan, "compared_px": n, "max_abs_diff": biggest}


def sides(p):
    """Which side of each threshold a score is on: change rule (after, before) and forest."""
    return np.stack([p <= 0.25, p > 0.5, p >= 0.75])


def scores_gpu(gpu, runner):
    """Same missing pixels; over the others mean |difference| <= GPU_MEAN and side changes x 1000 <= compared px."""
    a, b = gpu.astype("float64"), runner.astype("float64")
    same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    both = ~np.isnan(a) & ~np.isnan(b)
    n = int(both.sum())
    mean = float(np.abs(a[both] - b[both]).mean()) if n else None
    moved = int(np.any(sides(a[both]) != sides(b[both]), axis=0).sum()) if n else 0
    ok = same_nan and n > 0 and mean <= GPU_MEAN and moved * 1000 <= n
    return ok, {"same_missing": same_nan, "compared_px": n, "mean_abs_diff": mean, "side_changes_px": moved}


def change_maps(laptop, runner):
    """Same no-data (255) pixels; differing pixels x 1000 <= runner change pixels (equal maps if it has none)."""
    same_nodata = bool(np.array_equal(laptop == 255, runner == 255))
    data = (laptop != 255) & (runner != 255)
    differ = int((laptop[data] != runner[data]).sum())
    change = int((runner == 1).sum())
    ok = same_nodata and (differ == 0 if change == 0 else differ * 1000 <= change)
    return ok, {"same_no_data": same_nodata, "differing_px": differ, "runner_change_px": change}


def say(name, ok):
    print(f"{name}: {'pass' if ok else 'fail'}", flush=True)
    return ok


def items_check(estimate_path, runner_manifest_path):
    ok = same_items(read_json(estimate_path)["items"], read_json(runner_manifest_path)["after"]["estimate"]["items"])
    return say("items before the download", ok)


def layers(a_path, b_path):
    """Band 1 of two maps, and whether they are on the same grid."""
    (a, grid_a), (b, grid_b) = read(a_path), read(b_path)
    return a[0], b[0], grid_a == grid_b


def not_run(numbers, numbers_path):
    Path(numbers_path).write_text(json.dumps(numbers, indent=1) + "\n")
    return False


def maps_check(laptop, gpu, runner, numbers_path):
    lm = read_json(laptop / "release" / "run_manifest.json")
    rm = read_json(runner / "run_manifest.json")
    aoi, before, after = lm["aoi"], lm["before"]["season"], lm["after"]["season"]
    numbers = {"pair": [aoi, before, after]}

    # inputs: if one of these fails (or there are no maps), the maps are not compared
    first = [
        say(
            "same code commit, no uncommitted change",
            lm["code"]["commit"] == rm["code"]["commit"]
            and lm["code"]["dirty"] is False
            and rm["code"]["dirty"] is False,
        ),
        say("same pair", [rm["aoi"], rm["before"]["season"], rm["after"]["season"]] == [aoi, before, after]),
        say("same gate status", lm["gate"] == rm["gate"]),
        say("gate is PASS (maps exist)", lm["gate"] == rm["gate"] == "PASS"),
    ]
    if not all(first):
        return not_run(numbers, numbers_path)
    gpu_models = read_json(gpu / "models.json")
    inputs = [
        say("same items (estimate)", same_items(lm["after"]["estimate"]["items"], rm["after"]["estimate"]["items"])),
        say("same items (download)", same_items(lm["after"]["download"]["items"], rm["after"]["download"]["items"])),
        say(
            "same models (sha256)",
            lm["models"]["files_sha256"] == rm["models"]["files_sha256"] == gpu_models["files_sha256"],
        ),
        say("GPU folder holds a GPU run", gpu_models["device"] == "cuda"),
    ]
    older = f"{aoi}_{before}_composite.tif"
    older_sha = {"laptop": sha256(laptop / older), "gpu copy": sha256(gpu / older)}
    inputs.append(
        say(
            "same older composite (sha256)",
            older_sha["laptop"]
            == older_sha["gpu copy"]
            == lm["before"]["source"]["sha256"]
            == rm["before"]["source"]["sha256"],
        )
    )
    newer, count = f"{aoi}_{after}_composite.tif", f"{aoi}_{after}_valid_count.tif"
    numbers["sha256_for_information"] = {
        name: {"laptop": sha256(laptop / "release" / name), "runner": sha256(runner / name)} for name in [newer, count]
    }
    inputs.append(say("same new composite (pixels and grid)", same_pixels(laptop / "release" / newer, runner / newer)))
    inputs.append(
        say("same valid-count layer (pixels and grid)", same_pixels(laptop / "release" / count, runner / count))
    )
    inputs.append(say("GPU folder has the laptop's new composite", sha256(gpu / newer) == sha256(laptop / newer)))
    if not all(inputs):
        return not_run(numbers, numbers_path)

    # each map on its own; a map on another grid fails without being compared
    results = []
    for season in [before, after]:
        name = f"{aoi}_{season}_forest_prob.tif"
        lap, run_p, same_grid = layers(laptop / "release" / name, runner / name)
        ok, numbers[f"scores {season} CPU"] = scores_cpu(lap, run_p) if same_grid else (False, {"same_grid": False})
        results.append(say(f"forest scores {season}, laptop CPU vs runner CPU", ok))
        gpu_p, run_p, same_grid = layers(gpu / name, runner / name)
        ok, numbers[f"scores {season} GPU"] = scores_gpu(gpu_p, run_p) if same_grid else (False, {"same_grid": False})
        results.append(say(f"forest scores {season}, laptop GPU vs runner CPU", ok))
    for label, suffix in [("1 ha", "change"), ("0.5 ha", "change_05ha")]:
        name = f"{aoi}_{before}_{after}_{suffix}.tif"
        lap, run_c, same_grid = layers(laptop / "release" / name, runner / name)
        ok, numbers[f"change {label}"] = change_maps(lap, run_c) if same_grid else (False, {"same_grid": False})
        results.append(say(f"change map {label}, laptop CPU vs runner CPU", ok))
    Path(numbers_path).write_text(json.dumps(numbers, indent=1) + "\n")
    return all(results)


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == "items":
        good = items_check(args[1], args[2])
    elif len(args) == 5 and args[0] == "maps":
        good = maps_check(Path(args[1]), Path(args[2]), Path(args[3]), Path(args[4]))
    else:
        raise SystemExit(__doc__.split("\n\n")[1])
    sys.exit(0 if good else 1)
