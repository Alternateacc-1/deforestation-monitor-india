"""Drift report: the numbers checked by hand on tiny arrays, and which parts a run gets."""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

from defmon import annual
from defmon import predict as P

REPO = Path(__file__).resolve().parents[1]
AOI, BEFORE, AFTER = "hasdeo_large", "dj2025", "dj2026"

# training statistics of one band for the hand checks: decile edges 1..9, 1-99% range 0.5-9.5, mean 5, std 2
STATS = {"mean": 5.0, "std": 2.0, "q01": 0.5, "q99": 9.5, "psi_inner_edges": [1, 2, 3, 4, 5, 6, 7, 8, 9]}


def load_script(rel_path):
    spec = importlib.util.spec_from_file_location(Path(rel_path).stem, REPO / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dr = load_script("scripts/data/drift_report.py")


def test_band_drift_by_hand():
    values = np.array([0.0, 1.0, 1.5, 2.0, 9.5, 10.0])
    d = dr.band_drift(values, STATS)
    # mean (0 + 1 + 1.5 + 2 + 9.5 + 10) / 6 = 4.0, shift (4 - 5) / 2 = -0.5
    assert d["mean"] == 4.0 and d["mean_shift_std"] == -0.5
    # outside 0.5-9.5: 0.0 and 10.0; 9.5 itself is not outside -> 2 / 6
    assert d["outside_1_99"] == pytest.approx(2 / 6)
    # bins: 0.0 -> 0; 1.0 (on an edge) -> 1; 1.5 -> 1; 2.0 -> 2; 9.5 and 10.0 -> 9
    assert d["bin_counts"] == [1, 2, 1, 0, 0, 0, 0, 0, 0, 2]
    # PSI = 2 x (1/6 - 0.1) ln(1/6 / 0.1)          = 2 x 0.066667 x 0.510826 = 0.068110
    #     + 2 x (2/6 - 0.1) ln(2/6 / 0.1)          = 2 x 0.233333 x 1.203973 = 0.561854
    #     + 6 x (0.0001 - 0.1) ln(0.0001 / 0.1)    = 6 x 0.0999 x 6.907755   = 4.140508  (empty bins at 0.01%)
    assert d["psi"] == pytest.approx(4.770473, abs=1e-6)


def test_no_drift_gives_psi_zero():
    values = np.arange(10) + 0.5  # one value in each bin, all inside 0.5-9.5
    d = dr.band_drift(values, STATS)
    assert d["psi"] == 0.0 and d["outside_1_99"] == 0.0 and d["mean_shift_std"] == 0.0


def test_range_ends_are_inside():
    values = np.array([0.5, 9.5, 0.4999, 9.5001, 5.0])  # q01 and q99 themselves are inside, just past them is not
    assert dr.band_drift(values, STATS)["outside_1_99"] == pytest.approx(2 / 5)


def test_score_drift_by_hand():
    prob = np.array([[0.1, 0.25, 0.3], [0.5, 0.51, 0.75], [0.2, np.nan, 0.74]], "float32")
    d = dr.score_drift(prob)
    # 8 scores; forest (> 0.5): 0.51, 0.75, 0.74 -> 3 / 8
    # between 0.25 and 0.75, both ends open: 0.3, 0.5, 0.51, 0.74 -> 4 / 8
    assert d == {"n": 8, "forest_share": 3 / 8, "uncertain_share": 4 / 8}


def test_no_valid_pixel():
    assert dr.band_drift(np.array([]), STATS) == dr.NO_PIXEL
    assert dr.score_drift(np.full((2, 2), np.nan, "float32")) == dr.NO_PIXEL


# ---- whole runs on a small work folder


def write_tif(path, data, nodata):
    data = data if data.ndim == 3 else data[None]
    profile = {"driver": "GTiff", "height": data.shape[1], "width": data.shape[2], "count": data.shape[0]}
    profile.update(dtype=data.dtype, crs="EPSG:32644", transform=Affine(10, 0, 672070, 0, -10, 2540810), nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if data.shape[0] == 6:
            dst.descriptions = tuple(P.FILE_BANDS)


@pytest.fixture
def run(tmp_path, monkeypatch, no_network):
    """Work folder with a composite (two pixels without data), score maps, and training statistics in MODEL_DIR
    listed in a test hash file."""
    monkeypatch.setenv("WORK_DIR", str(tmp_path / "work"))
    folder = annual.work_dir(AOI, AFTER)
    annual.check_pair(folder, AOI, BEFORE, AFTER)
    comp = np.tile(np.arange(10, dtype="float32")[None, None, :] + 0.5, (6, 4, 1))  # 4 x 10 grid, values 0.5-9.5
    comp[2, 0, 0] = np.nan
    comp[:, 1, 1] = np.nan
    write_tif(folder / f"{AOI}_{AFTER}_composite.tif", comp, np.nan)
    for season, value in [(BEFORE, 0.9), (AFTER, 0.3)]:
        write_tif(folder / f"{AOI}_{season}_forest_prob.tif", np.full((4, 10), value, "float32"), np.nan)
    probs = [folder / f"{AOI}_{season}_forest_prob.tif" for season in [BEFORE, AFTER]]
    annual.write_record(folder / "predict_cpu.json", {}, {}, probs)
    models = tmp_path / "models"
    models.mkdir()
    stats = {"release": "models-v2", "bands": {b: STATS | {"psi_outer_edges": "-inf / +inf"} for b in P.FILE_BANDS}}
    (models / dr.TRAIN_STATS).write_text(json.dumps(stats))
    (tmp_path / "hashes").write_text(f"{P.sha256(models / dr.TRAIN_STATS)}  {dr.TRAIN_STATS}\n")
    monkeypatch.setenv("MODEL_DIR", str(models))
    monkeypatch.setattr(P, "HASH_FILE", tmp_path / "hashes")
    return folder


def write_gate(folder, status, downloaded=True):
    check = {"ok": True} if downloaded else "not run: nothing downloaded"
    (folder / "gate.json").write_text(json.dumps({"status": status, "checks": {"valid_pixels_after": check}}))


def report(folder):
    return json.loads((folder / "drift.json").read_text())


def test_pass_run_has_both_parts(run, capsys):
    write_gate(run, "PASS")
    dr.main(AOI, BEFORE, AFTER)
    r = report(run)
    # column c holds c + 0.5, so bin c; (0, 0) lacks red only and (1, 1) all bands: both left out of every band
    for band in P.FILE_BANDS:
        assert r["input"]["bands"][band]["bin_counts"] == [3, 3, 4, 4, 4, 4, 4, 4, 4, 4]
    assert r["scores"][BEFORE]["forest_share"] == 1.0 and r["scores"][AFTER]["uncertain_share"] == 1.0
    md = (run / "drift.md").read_text(encoding="utf-8")
    assert "no number here has a cut-off" in md and "can be real canopy change" in md and "| red |" in md
    record = json.loads((run / "drift_stage.json").read_text())
    assert set(record["inputs"]) == {
        "gate.json",
        f"{AOI}_{AFTER}_composite.tif",
        dr.TRAIN_STATS,
        f"{AOI}_{BEFORE}_forest_prob.tif",
        f"{AOI}_{AFTER}_forest_prob.tif",
    }
    printed = capsys.readouterr()
    assert not re.search(r"\d", printed.out + printed.err)  # no number at all on the screen


def test_insufficient_runs(run):
    write_gate(run, "INSUFFICIENT_DATA", downloaded=True)
    dr.main(AOI, BEFORE, AFTER)
    r = report(run)
    assert r["input"]["bands"]["nir"]["n"] == 38 and r["scores"] == "not made: no maps for this year"
    write_gate(run, "INSUFFICIENT_DATA", downloaded=False)
    dr.main(AOI, BEFORE, AFTER)
    r = report(run)
    assert r["input"] == "not made: no composite was downloaded"
    assert "Not made: no composite was downloaded." in (run / "drift.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("status", ["ITEMS_OK", "ERROR", "NOT_CHECKED"])
def test_needs_a_final_gate_result(run, status):
    write_gate(run, status)
    with pytest.raises(SystemExit, match="needs PASS or INSUFFICIENT_DATA"):
        dr.main(AOI, BEFORE, AFTER)
    assert not (run / "drift.json").exists()


def test_training_statistics_are_hash_checked(run):
    write_gate(run, "PASS")
    (Path(P.model_dir()) / dr.TRAIN_STATS).write_text("{}")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        dr.main(AOI, BEFORE, AFTER)


def test_score_maps_must_be_the_predicted_ones(run):
    write_gate(run, "PASS")
    write_tif(run / f"{AOI}_{AFTER}_forest_prob.tif", np.full((4, 10), 0.7, "float32"), np.nan)
    with pytest.raises(SystemExit, match="not the map of the CPU prediction"):
        dr.main(AOI, BEFORE, AFTER)
    assert not (run / "drift.json").exists()


@pytest.mark.parametrize(
    "change, match",
    [
        ({"release": "models-v1"}, "not the models-v2 statistics"),
        ({"drop": "q99"}, "has no"),
        ({"psi_inner_edges": [1, 2, 3]}, "9 inner PSI edges"),
    ],
)
def test_training_statistics_must_be_complete(run, change, match):
    models = Path(P.model_dir())
    stats = json.loads((models / dr.TRAIN_STATS).read_text())
    if "release" in change:
        stats["release"] = change["release"]
    elif "drop" in change:
        del stats["bands"]["red"][change["drop"]]
    else:
        stats["bands"]["red"]["psi_inner_edges"] = change["psi_inner_edges"]
    (models / dr.TRAIN_STATS).write_text(json.dumps(stats))
    P.HASH_FILE.write_text(f"{P.sha256(models / dr.TRAIN_STATS)}  {dr.TRAIN_STATS}\n")
    with pytest.raises(ValueError, match=match):
        dr.load_train_stats(models)
