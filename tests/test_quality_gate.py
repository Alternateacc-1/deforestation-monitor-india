"""The data-quality gate on small synthetic composites: every branch (PASS, INSUFFICIENT_DATA, ERROR)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
import yaml
from affine import Affine

from defmon import annual, bytecount, s2_items
from defmon import predict as P

REPO = Path(__file__).resolve().parents[1]
AOI, BEFORE, AFTER = "hasdeo_large", "dj2025", "dj2026"
N = 100  # a 100 x 100 test grid: 1% = 100 pixels, so the thresholds fall on whole pixels
GRID = {"crs": "EPSG:32644", "left": 672070, "top": 2540810, "width": N, "height": N, "res": 10}
TEST_AOI = {"s2_tile": "MGRS-44QPL", "grid": GRID, "bbox": [82.675, 22.709, 82.954, 22.967]}


def load_script(rel_path):
    spec = importlib.util.spec_from_file_location(Path(rel_path).stem, REPO / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DATES = ["2025-12-03", "2025-12-08", "2025-12-18", "2026-01-02", "2026-01-12"]


def write_tif(path, data, nodata, transform=None, crs="EPSG:32644"):
    data = data if data.ndim == 3 else data[None]
    transform = transform or Affine(10, 0, GRID["left"], 0, -10, GRID["top"])
    profile = {"driver": "COG", "height": data.shape[1], "width": data.shape[2], "count": data.shape[0]}
    profile.update(dtype=data.dtype, crs=crs, transform=transform, nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if data.shape[0] == 6:
            dst.descriptions = tuple(P.FILE_BANDS)


def write_estimate(folder, dates=DATES, clouds=None, max_cloud=40):
    clouds = clouds or [10.0] * len(dates)
    items = [
        {"id": f"item{i}", "datetime": f"{d}T05:20:00Z", "cloud_cover": c}
        for i, (d, c) in enumerate(zip(dates, clouds))
    ]
    est = {
        "aoi": AOI,
        "season": AFTER,
        "aoi_settings": s2_items.download_settings(TEST_AOI),
        "cap_mb": bytecount.CAP_MB,
        "max_cloud_pct": max_cloud,
        "items": items,
        "total_mb": 100.0,
        "over_cap": False,
    }
    (folder / "estimate.json").write_text(json.dumps(est))


def write_choice(folder, season=BEFORE):
    choice = {"season": season, "tag": "composites-v1", "file": f"{AOI}_{season}_composite.tif", "sha256": "0" * 64}
    (folder / "before_choice.json").write_text(json.dumps(choice))


def composite(n_nan=0):
    """6-band composite with n_nan pixels (first ones in row order) invalid in one band only."""
    bands = np.full((6, N, N), 0.05, "float32")
    bands[3].flat[:n_nan] = np.nan
    return bands


def counts(n_low=0):
    """Count layer with n_low pixels below 3 valid observations."""
    c = np.full((N, N), 7, "uint8")
    c.flat[:n_low] = 2
    return c


@pytest.fixture
def gate(tmp_path, monkeypatch, no_network):
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    qg = load_script("scripts/data/quality_gate.py")
    monkeypatch.setattr(qg.annual, "load_aoi", lambda name: TEST_AOI)
    folder = annual.work_dir(AOI, AFTER)
    write_estimate(folder)
    write_choice(folder)
    write_tif(folder / f"{AOI}_{BEFORE}_composite.tif", composite(), np.nan)
    write_tif(folder / f"{AOI}_{AFTER}_composite.tif", composite(), np.nan)
    write_tif(folder / f"{AOI}_{AFTER}_valid_count.tif", counts(), None)
    qg.folder = folder
    return qg


def run(qg, items_only=False):
    qg.main(AOI, BEFORE, AFTER, items_only)
    return json.loads((qg.folder / "gate.json").read_text())


def error(qg, match, items_only=False):
    with pytest.raises(SystemExit, match=match):
        qg.main(AOI, BEFORE, AFTER, items_only)
    report = json.loads((qg.folder / "gate.json").read_text())
    assert report["status"] == "ERROR" and not (qg.folder / "gate_stage.json").exists()
    return report


def test_thresholds_are_the_preregistered_ones():
    cfg = yaml.safe_load((REPO / "configs" / "quality.yaml").read_text())
    assert cfg == {"min_items": 5, "max_cloud_pct": 40, "min_valid_pct": 99.0, "min_obs": 3, "min_obs_pct": 95.0}


def test_pass_and_its_record(gate):
    report = run(gate)
    assert report["status"] == "PASS" and report["failed"] == []
    assert (report["aoi"], report["before"], report["after"]) == (AOI, BEFORE, AFTER)
    record = json.loads((gate.folder / "gate_stage.json").read_text())
    assert set(record["inputs"]) == {
        "estimate.json",
        "before_choice.json",
        "quality.yaml",
        f"{AOI}_{BEFORE}_composite.tif",
        f"{AOI}_{AFTER}_composite.tif",
        f"{AOI}_{AFTER}_valid_count.tif",
    }
    assert record["outputs"] == {"gate.json": P.sha256(gate.folder / "gate.json")}


def test_items_only(gate):
    assert run(gate, items_only=True)["status"] == "ITEMS_OK"
    write_estimate(gate.folder, DATES[:4])
    report = run(gate, items_only=True)
    assert report["status"] == "INSUFFICIENT_DATA" and report["failed"] == ["items"]
    assert report["checks"]["grid"] == "not run: nothing downloaded"
    error(gate, "no longer passes")  # the full gate runs only after downloads, which need a passed item check


def test_items_of_one_day_count_once(gate):
    write_estimate(gate.folder, DATES[:4] + [DATES[3]])  # 5 items, 4 dates
    report = run(gate, items_only=True)
    assert report["status"] == "INSUFFICIENT_DATA" and report["checks"]["items"]["items"] == 5


def test_cloud_cover_is_checked_on_the_record(gate):
    write_estimate(gate.folder, clouds=[10.0, 10.0, 40.0, 10.0, 10.0])  # 40 is not below 40
    error(gate, "item2 has no cloud cover or one at or above", items_only=True)
    write_estimate(gate.folder, max_cloud=50)
    error(gate, "cloud limit", items_only=True)


def test_estimate_problems_are_errors(gate):
    est = json.loads((gate.folder / "estimate.json").read_text())
    est["season"] = "dj2025"
    (gate.folder / "estimate.json").write_text(json.dumps(est))
    error(gate, "not hasdeo_large dj2026", items_only=True)
    write_estimate(gate.folder)
    est = json.loads((gate.folder / "estimate.json").read_text())
    for key, value, match in [
        ("aoi", "singrauli", "not hasdeo_large dj2026"),
        ("cap_mb", 99, "another cap"),
        ("aoi_settings", {"tile": "other"}, "other AOI settings"),
        ("over_cap", True, "above the cap"),
    ]:
        (gate.folder / "estimate.json").write_text(json.dumps({**est, key: value}))
        error(gate, match, items_only=True)
    (gate.folder / "estimate.json").unlink()
    error(gate, "estimate.json not found", items_only=True)


def test_before_choice_must_be_there_and_match(gate):
    write_choice(gate.folder, "dj2024")
    error(gate, "not for the before season dj2025", items_only=True)
    (gate.folder / "before_choice.json").unlink()
    error(gate, "before_choice.json not found", items_only=True)


def test_unknown_aoi_wrong_order_and_config_keys_are_errors(gate, monkeypatch):
    def unknown(name):
        raise KeyError(name)

    monkeypatch.setattr(gate.annual, "load_aoi", unknown)
    error(gate, "not in aois.yaml", items_only=True)
    with pytest.raises(SystemExit, match="must be earlier"):
        gate.main(AOI, AFTER, AFTER, True)
    assert json.loads((gate.folder / "gate.json").read_text())["status"] == "ERROR"
    monkeypatch.setattr(gate.annual, "load_aoi", lambda name: TEST_AOI)
    config = gate.folder / "quality.yaml"
    config.write_text("min_items: 5")
    monkeypatch.setattr(gate, "CONFIG", config)
    error(gate, "must have exactly the keys", items_only=True)


def test_valid_pixels_after_boundary(gate):
    write_tif(gate.folder / f"{AOI}_{AFTER}_composite.tif", composite(n_nan=100), np.nan)  # exactly 99.0% valid
    assert run(gate)["status"] == "PASS"
    write_tif(gate.folder / f"{AOI}_{AFTER}_composite.tif", composite(n_nan=101), np.nan)
    report = run(gate)
    assert report["status"] == "INSUFFICIENT_DATA" and report["failed"] == ["valid_pixels_after"]
    assert report["checks"]["valid_pixels_after"]["valid_px"] == 9899


def test_observations_boundary(gate):
    write_tif(gate.folder / f"{AOI}_{AFTER}_valid_count.tif", counts(n_low=500), None)  # exactly 95%
    assert run(gate)["status"] == "PASS"
    write_tif(gate.folder / f"{AOI}_{AFTER}_valid_count.tif", counts(n_low=501), None)
    report = run(gate)
    assert report["status"] == "INSUFFICIENT_DATA" and report["failed"] == ["observations_after"]


def test_before_composite_failing_is_an_error_first(gate):
    write_tif(gate.folder / f"{AOI}_{BEFORE}_composite.tif", composite(n_nan=101), np.nan)
    write_tif(gate.folder / f"{AOI}_{AFTER}_composite.tif", composite(n_nan=5000), np.nan)  # also too thin
    error(gate, "published before composite")


@pytest.mark.parametrize(
    "change",
    [
        {"crs": "EPSG:32643"},
        {"transform": Affine(10, 0, GRID["left"] + 10, 0, -10, GRID["top"])},
        {"shape": N - 1},
    ],
)
@pytest.mark.parametrize("which", ["before", "after", "count"])
def test_grid_mismatch_is_an_error(gate, change, which):
    names = {
        "before": f"{AOI}_{BEFORE}_composite.tif",
        "after": f"{AOI}_{AFTER}_composite.tif",
        "count": f"{AOI}_{AFTER}_valid_count.tif",
    }
    size = change.get("shape", N)
    data = counts()[:size, :size] if which == "count" else composite()[:, :size, :size]
    nodata = None if which == "count" else np.nan
    write_tif(gate.folder / names[which], data, nodata, change.get("transform"), change.get("crs", "EPSG:32644"))
    error(gate, f"grid of {names[which]}")


def test_float_noise_in_the_grid_passes(gate):
    shifted = Affine(10, 0, GRID["left"] + 1e-9, 0, -10, GRID["top"])
    write_tif(gate.folder / f"{AOI}_{AFTER}_composite.tif", composite(), np.nan, shifted)
    assert run(gate)["status"] == "PASS"


def test_missing_files_bands_and_grid_are_errors(gate, monkeypatch):
    for name in [f"{AOI}_{BEFORE}_composite.tif", f"{AOI}_{AFTER}_composite.tif", f"{AOI}_{AFTER}_valid_count.tif"]:
        moved = gate.folder / name
        moved.rename(gate.folder / "away.tif")
        error(gate, f"{name} not found")
        (gate.folder / "away.tif").rename(moved)
    write_tif(gate.folder / f"{AOI}_{AFTER}_valid_count.tif", counts(), None)
    write_tif(gate.folder / f"{AOI}_{AFTER}_composite.tif", composite()[:5], np.nan)
    error(gate, "does not have the 6 bands")
    monkeypatch.setattr(gate.annual, "load_aoi", lambda name: {"bbox": TEST_AOI["bbox"]})
    error(gate, "no pixel grid", items_only=True)


def test_a_crash_leaves_no_old_status(gate, monkeypatch):
    assert run(gate)["status"] == "PASS"

    def crash(*args):
        raise RuntimeError("disk gone")

    monkeypatch.setattr(gate, "run_gate", crash)
    with pytest.raises(RuntimeError):
        gate.main(AOI, BEFORE, AFTER)
    assert not (gate.folder / "gate.json").exists() and not (gate.folder / "gate_stage.json").exists()


def test_printed_output_has_no_shares(gate, capsys):
    write_tif(gate.folder / f"{AOI}_{AFTER}_composite.tif", composite(n_nan=123), np.nan)
    write_tif(gate.folder / f"{AOI}_{AFTER}_valid_count.tif", counts(n_low=777), None)
    report = run(gate)
    write_tif(gate.folder / f"{AOI}_{BEFORE}_composite.tif", composite(n_nan=456), np.nan)
    with pytest.raises(SystemExit) as stop:
        gate.main(AOI, BEFORE, AFTER)
    printed = capsys.readouterr()
    text = printed.out + printed.err + str(stop.value.code)
    assert report["status"] == "INSUFFICIENT_DATA" and "valid_pixels_after" in text
    assert "%" not in text
    for number in ["123", "777", "456", "9877", "9223", "9544", "98.77", "92.23", "95.44"]:
        assert number not in text
