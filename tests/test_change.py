"""The change rule: synthetic cases (always run) and the identity with the published Phase 1 maps (needs the data)."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

from defmon import change as C
from defmon.paths import ROOT

REPO = Path(__file__).resolve().parents[1]
PHASE1 = ["unet_change", "unet_change_05ha", "strata", "lgbm_change", "ndvi_change"]


def load_script(rel_path):
    spec = importlib.util.spec_from_file_location(Path(rel_path).stem, REPO / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_thresholds_opening_and_patch_size():
    before = np.full((40, 40), 0.9, "float32")
    after = np.full((40, 40), 0.9, "float32")
    after[2:12, 2:12] = 0.1  # 10 x 10 = 100 px block: kept (1 ha)
    after[20:29, 20:30] = 0.1  # 9 x 10 = 90 px: dropped at 1 ha, kept at 0.5 ha
    after[35, 2:30] = 0.1  # a 1 px line: removed by the opening
    before[2, 2] = 0.75  # exactly at the threshold still counts
    change, n = C.loss_map(C.candidates(before, after), C.MIN_PX)
    assert n == 1 and change.sum() == 100 and change[2:12, 2:12].all()
    change, n = C.loss_map(C.candidates(before, after), C.MIN_PX_SENS)
    assert n == 2 and change.sum() == 190
    after[2:12, 2:12] = 0.26  # just above 0.25: no candidate
    assert not C.candidates(before, after)[2:12, 2:12].any()


def test_patches_are_8_connected():
    cand = np.zeros((30, 30), bool)
    cand[0:8, 0:8] = True  # 64 px
    cand[8:14, 8:14] = True  # 36 px, touching the first block only at a corner
    change, n = C.loss_map(cand, C.MIN_PX)
    assert n == 1 and change.sum() == 100  # one 8-connected patch of 100 px


def test_nan_is_never_a_candidate():
    p = np.array([[np.nan, 0.9]], "float32")
    assert not C.candidates(p, np.array([[0.1, np.nan]], "float32")).any()


def test_yearly_mask():
    before = np.full((30, 30), 0.9, "float32")
    after = np.full((30, 30), 0.9, "float32")
    after[5:15, 5:15] = 0.1  # 100 px block
    bands = np.ones((6, 30, 30), "float32")
    bands[3, 9, 9] = np.nan  # one band missing at one pixel inside the block
    valid = C.valid_pixels(bands)
    assert valid.sum() == 899
    without, _ = C.loss_map(C.candidates(before, after), C.MIN_PX)
    masked, n = C.loss_map(C.candidates(before, after, valid), C.MIN_PX)
    assert without.sum() == 100
    # without the masked pixel the block has fewer than 100 px, so it is dropped
    assert n == 0 and masked.sum() == 0
    out = C.yearly_map(masked, valid)
    assert out[9, 9] == C.NODATA and set(np.unique(out)) == {0, C.NODATA}


def test_yearly_change_files(tmp_path):
    yc = load_script("scripts/predict/make_yearly_change.py")
    profile = {"driver": "GTiff", "height": 30, "width": 30, "count": 1, "dtype": "float32", "crs": "EPSG:32644"}
    profile["transform"] = Affine(10, 0, 672070, 0, -10, 2540810)
    before = np.full((30, 30), 0.9, "float32")
    after = before.copy()
    after[5:15, 5:15] = 0.1
    for name, a in [("b", before), ("a", after)]:
        with rasterio.open(tmp_path / f"{name}.tif", "w", **profile) as dst:
            dst.write(a, 1)
    valid = np.ones((30, 30), bool)
    valid[0, 0] = False
    paths, numbers = yc.write_change_maps(tmp_path / "b.tif", tmp_path / "a.tif", tmp_path, "x", valid)
    with rasterio.open(paths[0]) as src:
        m = src.read(1)
        assert src.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG" and src.nodata == 255
        assert src.transform == profile["transform"]
    assert m[0, 0] == 255 and m[5:15, 5:15].all() and numbers["change"] == {"px": 100, "patches": 1, "ha": 1.0}


def same_raster(a, b):
    with rasterio.open(a) as x, rasterio.open(b) as y:
        return bool(x.crs == y.crs and x.transform == y.transform and np.array_equal(x.read(1), y.read(1)))


def phase1_inputs():
    oof = ROOT / "outputs" / "oof"
    needed = [
        oof / f"{m}_cv_{s}_{k}.tif"
        for m, k in [("unet", "prob"), ("lgbm", "prob"), ("ndvi", "pred")]
        for s in "t1 t2".split()
    ]
    needed += [ROOT / "outputs" / "change" / f"hasdeo_large_{n}.tif" for n in PHASE1]
    if not all(p.is_file() for p in needed):
        pytest.skip("Phase 1 out-of-fold maps not on this machine")
    return oof


def test_yearly_stage_gives_the_phase1_map(tmp_path):
    oof = phase1_inputs()
    yc = load_script("scripts/predict/make_yearly_change.py")
    paths, _ = yc.write_change_maps(oof / "unet_cv_t1_prob.tif", oof / "unet_cv_t2_prob.tif", tmp_path, "x")
    for path, name in zip(paths, ["unet_change", "unet_change_05ha"]):
        assert same_raster(ROOT / "outputs" / "change" / f"hasdeo_large_{name}.tif", path), name


def test_phase1_script_gives_the_published_outputs(tmp_path):
    phase1_inputs()
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "DEFMON_ROOT": str(ROOT)}
    script = str(REPO / "scripts" / "predict" / "make_change_map.py")
    subprocess.run([sys.executable, script, "--out", str(tmp_path)], env=env, check=True, capture_output=True)
    for name in PHASE1:
        assert same_raster(
            ROOT / "outputs" / "change" / f"hasdeo_large_{name}.tif", tmp_path / f"hasdeo_large_{name}.tif"
        ), name
    counts = ROOT / "data" / "hasdeo_large_change_counts.json"
    same = json.loads(counts.read_text()) == json.loads((tmp_path / "hasdeo_large_change_counts.json").read_text())
    assert same  # a boolean, so a failure prints no counts
