"""The laptop-vs-runner pilot check on small synthetic folders: what passes, what fails, and that only pass / fail
lines are printed."""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pilot_parity", REPO / "scripts" / "data" / "pilot_parity.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)

AOI, BEFORE, AFTER = "hasdeo_large", "dj2025", "dj2026"
N = 40  # 40 x 40 = 1600 pixels
LINE = re.compile(r"[^:\n]+: (pass|fail)|map comparison: not run \(an input check failed\)")
ITEMS = [
    {
        "id": f"S2_{i}",
        "datetime": f"2026-01-0{i}T05:20:00Z",
        "cloud_cover": 3.0,
        "processing_baseline": "05.11",
        "updated": "2026-01-10T00:00:00Z",
    }
    for i in range(1, 7)
]


def write(path, data, nodata=None):
    data = data if data.ndim == 3 else data[None]
    profile = {"driver": "GTiff", "height": N, "width": N, "count": data.shape[0], "dtype": data.dtype}
    profile.update(crs="EPSG:32644", transform=from_origin(500000, 2500000, 10, 10), nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)


def manifest(older_sha):
    return {
        "aoi": AOI,
        "before": {"season": BEFORE, "source": {"sha256": older_sha}},
        "after": {"season": AFTER, "estimate": {"items": ITEMS}, "download": {"items": ITEMS}},
        "code": {"commit": "abc", "dirty": False},
        "models": {"files_sha256": {"unet_all_seed0_v2.pt": "m0"}},
        "gate": "PASS",
    }


@pytest.fixture
def pilot(tmp_path):
    """laptop/, gpu/ and runner/ folders that agree in every check."""
    rng = np.random.default_rng(0)
    comp = rng.random((6, N, N)).astype("float32")
    comp[:, 0, :3] = np.nan  # a few pixels without data
    count = np.full((N, N), 6, "uint8")
    probs = {s: rng.random((N, N)).astype("float32") for s in [BEFORE, AFTER]}
    for p in probs.values():
        p[0, :3] = np.nan
    change = np.zeros((N, N), "uint8")
    change[10:30, 10:30] = 1  # 400 change pixels
    change[0, :3] = 255
    laptop, gpu, runner = tmp_path / "laptop", tmp_path / "gpu", tmp_path / "runner"
    for folder in [laptop / "release", gpu, runner]:
        folder.mkdir(parents=True)
    older = rng.random((6, N, N)).astype("float32")
    for folder in [laptop, gpu]:
        write(folder / f"{AOI}_{BEFORE}_composite.tif", older)
        write(folder / f"{AOI}_{AFTER}_composite.tif", comp)
    for folder in [laptop / "release", runner]:
        write(folder / f"{AOI}_{AFTER}_composite.tif", comp)
        write(folder / f"{AOI}_{AFTER}_valid_count.tif", count, 0)
        write(folder / f"{AOI}_{BEFORE}_{AFTER}_change.tif", change, 255)
        write(folder / f"{AOI}_{BEFORE}_{AFTER}_change_05ha.tif", change, 255)
    for folder in [laptop / "release", gpu, runner]:
        for s, p in probs.items():
            write(folder / f"{AOI}_{s}_forest_prob.tif", p, np.nan)
    older_sha = pp.sha256(laptop / f"{AOI}_{BEFORE}_composite.tif")
    for path in [laptop / "release" / "run_manifest.json", runner / "run_manifest.json"]:
        path.write_text(json.dumps(manifest(older_sha)))
    (gpu / "models.json").write_text(json.dumps({"files_sha256": {"unet_all_seed0_v2.pt": "m0"}}))
    return laptop, gpu, runner, tmp_path / "numbers.json"


def run(pilot, capsys):
    ok = pp.maps_check(*pilot)
    lines = capsys.readouterr().out.splitlines()
    assert all(LINE.fullmatch(line) for line in lines), lines  # nothing but pass / fail lines
    return ok, {line.rsplit(": ", 1)[0]: line.rsplit(": ", 1)[1] for line in lines}


def edit_tif(path, change):
    with rasterio.open(path) as src:
        data, nodata = src.read(), src.nodata
    change(data)
    write(path, data, nodata)


def test_folders_that_agree_pass_and_keep_the_numbers_apart(pilot, capsys):
    ok, said = run(pilot, capsys)
    assert ok and set(said.values()) == {"pass"} and len(said) == 16
    numbers = json.loads(pilot[3].read_text())
    assert numbers["change 1 ha"] == {"same_no_data": True, "differing_px": 0, "runner_change_px": 400}
    assert numbers["scores dj2026 GPU"]["compared_px"] == N * N - 3


def test_cpu_scores_one_pixel_over_the_tolerance_fails(pilot, capsys):
    laptop = pilot[0]
    edit_tif(
        laptop / "release" / f"{AOI}_{AFTER}_forest_prob.tif", lambda d: d.__setitem__((0, 5, 5), d[0, 5, 5] + 2e-4)
    )
    ok, said = run(pilot, capsys)
    assert not ok
    assert said[f"forest scores {AFTER}, laptop CPU vs runner CPU"] == "fail"
    assert said[f"forest scores {BEFORE}, laptop CPU vs runner CPU"] == "pass"


def test_a_different_missing_pixel_fails(pilot, capsys):
    edit_tif(pilot[1] / f"{AOI}_{BEFORE}_forest_prob.tif", lambda d: d.__setitem__((0, 9, 9), np.nan))
    ok, said = run(pilot, capsys)
    assert not ok and said[f"forest scores {BEFORE}, laptop GPU vs runner CPU"] == "fail"


def set_side_changes(path, k):
    """Move k pixels of a score map to the other side of 0.5 (scores 0.3 <-> 0.6 keep the other sides)."""

    def change(d):
        d[0, 20:30, 20:30] = 0.3
        flat = d[0, 20:30, 20:30].reshape(-1)
        flat[:k] = 0.6
        d[0, 20:30, 20:30] = flat.reshape(10, 10)

    edit_tif(path, change)


@pytest.mark.parametrize("k, result", [(1, "pass"), (2, "fail")])
def test_gpu_side_changes_limit_is_one_in_a_thousand(pilot, capsys, k, result):
    # 1597 compared pixels: 1 side change x 1000 <= 1597 passes, 2 do not
    laptop, gpu, runner, _ = pilot
    for folder in [laptop / "release", runner]:
        set_side_changes(folder / f"{AOI}_{AFTER}_forest_prob.tif", 0)
    set_side_changes(gpu / f"{AOI}_{AFTER}_forest_prob.tif", k)
    ok, said = run(pilot, capsys)
    assert said[f"forest scores {AFTER}, laptop GPU vs runner CPU"] == result


def test_gpu_mean_difference_over_the_tolerance_fails(pilot, capsys):
    edit_tif(pilot[1] / f"{AOI}_{BEFORE}_forest_prob.tif", lambda d: np.copyto(d, np.clip(d + 0.0011, 0, None)))
    ok, said = run(pilot, capsys)
    assert said[f"forest scores {BEFORE}, laptop GPU vs runner CPU"] == "fail"


@pytest.mark.parametrize("differ, result", [(0, "pass"), (1, "fail")])
def test_change_map_limit(pilot, capsys, differ, result):
    # 400 runner change pixels: one differing pixel is 1000 > 400
    laptop = pilot[0]
    if differ:
        edit_tif(laptop / "release" / f"{AOI}_{BEFORE}_{AFTER}_change.tif", lambda d: d.__setitem__((0, 35, 35), 1))
    ok, said = run(pilot, capsys)
    assert said["change map 1 ha, laptop CPU vs runner CPU"] == result
    assert said["change map 0.5 ha, laptop CPU vs runner CPU"] == "pass"


def test_change_map_rules_on_arrays():
    runner = np.zeros((100, 100), "uint8")
    runner[:20, :50] = 1  # 1000 change pixels: one difference is allowed, two are not
    laptop = runner.copy()
    laptop[50, 50] = 1
    assert pp.change_maps(laptop, runner)[0]
    laptop[51, 51] = 1
    assert not pp.change_maps(laptop, runner)[0]
    empty = np.zeros((10, 10), "uint8")
    one = empty.copy()
    one[0, 0] = 1
    assert pp.change_maps(empty, empty)[0] and not pp.change_maps(one, empty)[0]  # no change: maps must be equal
    nodata = empty.copy()
    nodata[0, 0] = 255
    assert not pp.change_maps(nodata, empty)[0]


def test_changed_items_stop_before_any_map(pilot, capsys):
    laptop, _, runner, numbers = pilot
    m = json.loads((runner / "run_manifest.json").read_text())
    m["after"]["download"]["items"][0]["updated"] = "2026-02-01T00:00:00Z"
    (runner / "run_manifest.json").write_text(json.dumps(m))
    ok, said = run(pilot, capsys)
    assert not ok and said["same items (download)"] == "fail"
    assert not any(name.startswith(("forest scores", "change map")) for name in said)
    assert "scores dj2025 CPU" not in json.loads(numbers.read_text())


def test_a_new_composite_with_other_pixels_fails(pilot, capsys):
    edit_tif(pilot[2] / f"{AOI}_{AFTER}_composite.tif", lambda d: d.__setitem__((3, 4, 4), d[3, 4, 4] + 1e-6))
    ok, said = run(pilot, capsys)
    assert not ok and said["same new composite (pixels and grid)"] == "fail"


def test_a_dirty_laptop_run_fails(pilot, capsys):
    path = pilot[0] / "release" / "run_manifest.json"
    m = json.loads(path.read_text())
    m["code"]["dirty"] = True
    path.write_text(json.dumps(m))
    ok, said = run(pilot, capsys)
    assert not ok and said["same code commit, no uncommitted change"] == "fail"


def test_items_before_the_download(tmp_path, capsys):
    est, rm = tmp_path / "estimate.json", tmp_path / "run_manifest.json"
    est.write_text(json.dumps({"items": list(reversed(ITEMS))}))  # order does not matter
    rm.write_text(json.dumps({"after": {"estimate": {"items": ITEMS}}}))
    assert pp.items_check(est, rm)
    est.write_text(json.dumps({"items": ITEMS[:-1]}))
    assert not pp.items_check(est, rm)
    assert capsys.readouterr().out == "items before the download: pass\nitems before the download: fail\n"
