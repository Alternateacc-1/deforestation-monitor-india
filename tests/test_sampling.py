"""The Phase 1 reference-point samplers on synthetic maps: same draw for the same seed, planned counts, spacing,
shuffled ids, a blind sheet without strata, and the change sampler's little-change fallbacks.

Each script runs as it was used, in its own process, with DEFMON_ROOT pointing at a temporary folder.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine

REPO = Path(__file__).resolve().parents[1]
AOI = "synthetic"
SIZE = 400  # 4 x 4 km at 10 m
LEFT, TOP = 672070, 2540810
TRANSFORM = Affine(10, 0, LEFT, 0, -10, TOP)


def write_map(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "height": SIZE, "width": SIZE, "count": 1, "dtype": data.dtype}
    with rasterio.open(path, "w", crs="EPSG:32644", transform=TRANSFORM, **profile) as dst:
        dst.write(data, 1)


def run(script, root, *args):
    (root / "data").mkdir(exist_ok=True)
    env = {**os.environ, "DEFMON_ROOT": str(root), "PYTHONPATH": str(REPO / "src")}
    done = subprocess.run([sys.executable, str(REPO / script), AOI, *args], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr  # the script's own error shows in the test report


def min_distance(a, b=None):
    """Smallest distance in metres between the points of a (or between a and b), from row / col pixel centres."""
    xy_a = np.c_[LEFT + (a["col"] + 0.5) * 10, TOP - (a["row"] + 0.5) * 10]
    xy_b = xy_a if b is None else np.c_[LEFT + (b["col"] + 0.5) * 10, TOP - (b["row"] + 0.5) * 10]
    d = np.hypot(*(xy_a[:, None, :] - xy_b[None, :, :]).transpose(2, 0, 1))
    if b is None:
        d[np.diag_indices(len(a))] = np.inf
    return d.min()


def check_ids_and_sheet(key, sheet, columns):
    assert key.point_id.tolist() == list(range(1, len(key) + 1))
    assert not key.stratum.is_monotonic_increasing and not key.stratum.is_monotonic_decreasing  # shuffled
    assert sheet.columns.tolist() == columns  # no stratum, row or col on the sheet that is labelled
    assert sheet.point_id.tolist() == key.point_id.tolist()


def test_forest_sampler(tmp_path):
    prob = np.full((SIZE, SIZE), 0.2, "float32")
    prob[:, :150] = 0.9  # forest on the left
    write_map(tmp_path / "outputs" / AOI / f"{AOI}_t2_unet_deployed.tif", prob)
    run("scripts/evaluate/sample_forest_points.py", tmp_path)
    key_path = tmp_path / "data" / f"{AOI}_t2_refpoints_key.csv"
    first = key_path.read_bytes()
    run("scripts/evaluate/sample_forest_points.py", tmp_path)
    assert key_path.read_bytes() == first  # same seed, same draw

    key = pd.read_csv(key_path)
    assert len(key) == 100 and (key.stratum.value_counts().sort_index() == [50, 50]).all()
    assert (key.stratum == (prob[key.row, key["col"]] > 0.5)).all()
    assert min_distance(key) >= 100  # 100 m between all points
    sheet = pd.read_csv(tmp_path / "outputs" / f"{AOI}_t2_refpoints_to_label.csv")
    check_ids_and_sheet(key, sheet, ["point_id", "lat", "lon", "my_label"])
    strata = json.loads((tmp_path / "data" / f"{AOI}_t2_refpoints_strata.json").read_text())
    assert strata["N_h"] == {"1": SIZE * 150, "0": SIZE * 250} and strata["seed"] == 42


def change_run(tmp_path, strata):
    write_map(tmp_path / "outputs" / "change" / f"{AOI}_strata.tif", strata)
    run("scripts/evaluate/sample_change_points.py", tmp_path)
    key = pd.read_csv(tmp_path / "data" / f"{AOI}_change_refpoints_key.csv")
    info = json.loads((tmp_path / "data" / f"{AOI}_change_refpoints_strata.json").read_text())
    return key, info


def test_change_sampler(tmp_path):
    strata = np.full((SIZE, SIZE), 4, "uint8")  # other
    strata[:, 200:] = 2  # stable forest
    strata[50:150, 50:150] = 1  # change, 1 km2
    strata[250:310, 50:110] = 3  # possible loss, 3,600 px
    key, info = change_run(tmp_path, strata)
    first = (tmp_path / "data" / f"{AOI}_change_refpoints_key.csv").read_bytes()
    change_run(tmp_path, strata)
    assert (tmp_path / "data" / f"{AOI}_change_refpoints_key.csv").read_bytes() == first

    assert len(key) == 80 and key.stratum.value_counts().to_dict() == {1: 32, 2: 16, 3: 16, 4: 16}
    assert info["fallbacks"] == {} and (key.stratum == strata[key.row, key["col"]]).all()
    assert min_distance(key) >= 100
    sheet = pd.read_csv(tmp_path / "outputs" / f"{AOI}_change_refpoints_to_label.csv")
    check_ids_and_sheet(key, sheet, ["point_id", "lat", "lon", "my_label_t1", "my_label_t2", "small_clearing"])


def test_change_sampler_with_little_change(tmp_path):
    strata = np.full((SIZE, SIZE), 4, "uint8")
    strata[:, 200:] = 2
    strata[50:70, 50:70] = 1  # 200 m square: far fewer than 32 points fit, even at 50 m
    strata[250:280, 50:80] = 3  # 900 px: below 2,000, merged into other
    key, info = change_run(tmp_path, strata)
    n_change = int((key.stratum == 1).sum())
    assert 0 < n_change < 32 and len(key) == 80
    assert info["fallbacks"]["possible_loss"].startswith("merged into other")
    assert info["fallbacks"]["change"] == "50 m inside the change stratum" and "change_short" in info["fallbacks"]
    # the shortfall goes equally to stable forest and other (stratum 3 is gone)
    missing = 32 - n_change
    planned = {2: 16 + missing // 2 + missing % 2, 4: 32 + missing // 2}
    assert key[key.stratum != 1].stratum.value_counts().to_dict() == planned
    change, rest = key[key.stratum == 1], key[key.stratum != 1]
    assert min_distance(change) >= 50 and min_distance(rest) >= 100 and min_distance(change, rest) >= 100


def test_change_sampler_without_change(tmp_path):
    strata = np.full((SIZE, SIZE), 4, "uint8")
    strata[:, 200:] = 2
    strata[250:310, 50:110] = 3
    key, info = change_run(tmp_path, strata)
    assert info["fallbacks"] == {"change": "no change mapped"}
    # the 32 change points go to strata 2, 3, 4 as +11, +11, +10
    assert key.stratum.value_counts().to_dict() == {2: 27, 3: 27, 4: 26} and min_distance(key) >= 100
