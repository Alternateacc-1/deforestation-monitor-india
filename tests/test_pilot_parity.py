"""The laptop-vs-runner pilot check on small synthetic folders: what passes, what fails, and that only pass / fail
lines are printed."""

import importlib.util
import json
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
# every line the check may print: its own check names with pass / fail, nothing else
NAMES = [
    "same code commit, no uncommitted change",
    "same pair",
    "same gate status",
    "gate is PASS (maps exist)",
    "same items (estimate)",
    "same items (download)",
    "same models (sha256)",
    "GPU folder holds a GPU run",
    "same older composite (sha256)",
    "same new composite (pixels and grid)",
    "same valid-count layer (pixels and grid)",
    "GPU folder has the laptop's new composite",
] + [f"forest scores {s}, laptop {d} vs runner CPU" for s in ["dj2025", "dj2026"] for d in ["CPU", "GPU"]]
NAMES += ["change map 1 ha, laptop CPU vs runner CPU", "change map 0.5 ha, laptop CPU vs runner CPU"]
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
    (gpu / "models.json").write_text(json.dumps({"files_sha256": {"unet_all_seed0_v2.pt": "m0"}, "device": "cuda"}))
    return laptop, gpu, runner, tmp_path / "numbers.json"


def run(pilot, capsys):
    ok = pp.maps_check(*pilot)
    lines = capsys.readouterr().out.splitlines()
    allowed = {f"{n}: {r}" for n in NAMES for r in ["pass", "fail"]}
    assert set(lines) <= allowed, lines  # nothing but pass / fail lines
    return ok, {line.rsplit(": ", 1)[0]: line.rsplit(": ", 1)[1] for line in lines}


def edit_tif(path, change):
    with rasterio.open(path) as src:
        data, nodata = src.read(), src.nodata
    change(data)
    write(path, data, nodata)


def test_folders_that_agree_pass_and_keep_the_numbers_apart(pilot, capsys):
    ok, said = run(pilot, capsys)
    assert ok and set(said.values()) == {"pass"} and len(said) == len(NAMES) == 18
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


def test_cpu_limit_on_arrays():
    runner = np.zeros(1000)
    laptop = runner.copy()
    laptop[0] = 1e-4  # exactly the limit passes
    assert pp.scores_cpu(laptop, runner)[0]
    laptop[0] = 0.9e-4
    assert pp.scores_cpu(laptop, runner)[0]
    laptop[0] = 1.1e-4
    assert not pp.scores_cpu(laptop, runner)[0]
    laptop[0] = np.nan  # missing on one side only
    assert not pp.scores_cpu(laptop, runner)[0]


@pytest.mark.parametrize(
    "runner_value, gpu_value",
    [(0.25, 0.2501), (0.5, 0.5001), (0.75, 0.7499), (0.2501, 0.25), (0.5001, 0.5), (0.7499, 0.75)],
)
def test_each_threshold_counts_a_side_change(runner_value, gpu_value):
    runner = np.full(1000, 0.4)
    gpu = runner.copy()
    runner[0], gpu[0] = runner_value, gpu_value
    ok, numbers = pp.scores_gpu(gpu, runner)
    assert numbers["side_changes_px"] == 1
    assert ok  # 1 x 1000 <= 1000 compared pixels: exactly the limit
    runner[1], gpu[1] = runner_value, gpu_value
    assert not pp.scores_gpu(gpu, runner)[0]  # 2 x 1000 > 1000


def test_gpu_mean_limit_on_arrays():
    runner = np.zeros(1000)
    gpu = runner.copy()
    gpu[0] = 1.0  # mean |difference| 1.0 / 1000 = 0.001 exactly (and one side change, also at its limit)
    assert pp.scores_gpu(gpu, runner)[0]
    gpu[1] = 0.02  # mean 0.00102, no other side change
    assert not pp.scores_gpu(gpu, runner)[0]


def test_change_pixels_are_counted_on_the_runner_map():
    runner = np.zeros((100, 100), "uint8")
    runner.reshape(-1)[:999] = 1  # 999 change pixels on the runner map
    laptop = runner.copy()
    laptop.reshape(-1)[999] = 1  # one more on the laptop: 1 x 1000 > 999
    assert not pp.change_maps(laptop, runner)[0]
    assert pp.change_maps(runner, laptop)[0]  # against 1000 runner change pixels it passes


def break_gate(lm, rm, gpu):
    rm["gate"] = "INSUFFICIENT_DATA"


def break_both_gates(lm, rm, gpu):
    lm["gate"] = rm["gate"] = "INSUFFICIENT_DATA"  # equal, but there are no maps
    del lm["models"], rm["models"]


def break_commit(lm, rm, gpu):
    rm["code"]["commit"] = "def"


def break_estimate_items(lm, rm, gpu):
    rm["after"]["estimate"]["items"][0]["cloud_cover"] = 4.0


def break_gpu_models(lm, rm, gpu):
    gpu["files_sha256"]["unet_all_seed0_v2.pt"] = "other"


def break_laptop_older_sha(lm, rm, gpu):
    lm["before"]["source"]["sha256"] = "0" * 64


def break_runner_dirty(lm, rm, gpu):
    rm["code"]["dirty"] = True


def break_pair(lm, rm, gpu):
    rm["after"]["season"] = "dj2027"


def break_runner_older_sha(lm, rm, gpu):
    rm["before"]["source"]["sha256"] = "0" * 64


def break_models(lm, rm, gpu):
    rm["models"]["files_sha256"]["unet_all_seed0_v2.pt"] = "other"


def break_gpu_device(lm, rm, gpu):
    gpu["device"] = "cpu"


@pytest.mark.parametrize(
    "breaks, check",
    [
        (break_gate, "same gate status"),
        (break_both_gates, "gate is PASS (maps exist)"),
        (break_commit, "same code commit, no uncommitted change"),
        (break_estimate_items, "same items (estimate)"),
        (break_gpu_models, "same models (sha256)"),
        (break_laptop_older_sha, "same older composite (sha256)"),
        (break_runner_dirty, "same code commit, no uncommitted change"),
        (break_pair, "same pair"),
        (break_runner_older_sha, "same older composite (sha256)"),
        (break_models, "same models (sha256)"),
        (break_gpu_device, "GPU folder holds a GPU run"),
    ],
)
def test_each_input_check_stops_the_maps(pilot, capsys, breaks, check):
    laptop, gpu, runner, _ = pilot
    paths = [laptop / "release" / "run_manifest.json", runner / "run_manifest.json", gpu / "models.json"]
    docs = [json.loads(path.read_text()) for path in paths]
    breaks(*docs)
    for path, doc in zip(paths, docs):
        path.write_text(json.dumps(doc))
    ok, said = run(pilot, capsys)
    assert not ok and said[check] == "fail"
    assert not any(name.startswith(("forest scores", "change map")) for name in said)
    assert pilot[3].exists()  # the numbers file is written on an early stop too


@pytest.mark.parametrize(
    "where, check",
    [
        ("runner count", "same valid-count layer (pixels and grid)"),
        ("gpu composite", "GPU folder has the laptop's new composite"),
        ("gpu older composite", "same older composite (sha256)"),
    ],
)
def test_input_files_that_differ_stop_the_maps(pilot, capsys, where, check):
    laptop, gpu, runner, _ = pilot
    if where == "runner count":
        edit_tif(runner / f"{AOI}_{AFTER}_valid_count.tif", lambda d: d.__setitem__((0, 1, 1), 5))
    elif where == "gpu composite":
        edit_tif(gpu / f"{AOI}_{AFTER}_composite.tif", lambda d: d.__setitem__((0, 1, 1), 0.5))
    else:
        edit_tif(gpu / f"{AOI}_{BEFORE}_composite.tif", lambda d: d.__setitem__((0, 1, 1), 0.5))
    ok, said = run(pilot, capsys)
    assert not ok and said[check] == "fail"
    assert not any(name.startswith(("forest scores", "change map")) for name in said)


def test_a_map_on_another_grid_fails(pilot, capsys):
    path = pilot[2] / f"{AOI}_{BEFORE}_{AFTER}_change_05ha.tif"
    with rasterio.open(path, "r+") as dst:  # same pixels, shifted by one pixel
        dst.transform = from_origin(500010, 2500000, 10, 10)
    ok, said = run(pilot, capsys)
    assert not ok and said["change map 0.5 ha, laptop CPU vs runner CPU"] == "fail"
    assert said["change map 1 ha, laptop CPU vs runner CPU"] == "pass"


@pytest.mark.parametrize("other", ["transform", "crs", "dtype", "bands"])
def test_same_pixels_needs_the_same_grid_bands_and_type(tmp_path, other):
    data = np.arange(N * N, dtype="uint8").reshape(N, N)
    write(tmp_path / "a.tif", data, 0)
    b = tmp_path / "b.tif"
    if other == "dtype":
        write(b, data.astype("uint16"), 0)
    elif other == "bands":
        write(b, np.stack([data, data]), 0)
    else:
        write(b, data, 0)
        with rasterio.open(b, "r+") as dst:
            if other == "transform":
                dst.transform = from_origin(500010, 2500000, 10, 10)
            else:
                dst.crs = "EPSG:32643"
    assert pp.same_pixels(tmp_path / "a.tif", tmp_path / "a.tif")
    assert not pp.same_pixels(tmp_path / "a.tif", b)
