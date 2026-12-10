"""Parity of the released models on parity_fixtures_v2.npz: this machine's CPU against the laptop's numbers.

The fixtures hold 4 windows of the hasdeo_large Dec 2024 - Jan 2025 composite and the laptop's output on them (GPU
fp16 and CPU fp32 for each U-Net and their mean, LightGBM on the CPU). Here the same windows are predicted on the
CPU (fp32, 4 threads, as the yearly run) and compared with the pre-registered tolerances in
docs/PREREGISTRATION.md. A failure is reported or its cause fixed; the tolerances are never changed.
Needs MODEL_DIR with the downloaded models-v2 files (tests.yml downloads them).
"""

import importlib.util
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pytest

from defmon import change as C
from defmon import predict as P

FIXTURES = "parity_fixtures_v2.npz"
OFFSETS = [[2176, 1536], [128, 2432], [2176, 128], [2176, 1024]]  # (row, col) of the windows, drawn before
MAX_ABS_CPU = 1e-4  # runner CPU vs laptop CPU, max |difference| of the 3-seed mean
MEAN_ABS_GPU = 0.001  # runner CPU vs laptop GPU, mean |difference| of the 3-seed mean
SIDE_PER_MILLE = 1  # runner CPU vs laptop GPU, at most 0.1% of pixels change side of a threshold
MAX_ABS_LGBM = 1e-6  # LightGBM, max |difference|
THREADS = 4  # as the yearly run
REPO = Path(__file__).resolve().parents[1]


def cpu_name():
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


@pytest.fixture(scope="module")
def fixtures():
    if not os.environ.get("MODEL_DIR"):
        pytest.skip("MODEL_DIR not set")
    folder = P.model_dir()
    P.verify_files(folder, [FIXTURES])  # sha256 against models/models-v2.sha256
    with np.load(folder / FIXTURES) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def runner(fixtures):
    """The fixture windows predicted on this machine's CPU with the released, hash-checked models."""
    import torch

    folder = P.model_dir()
    members = P.load_stats(folder)["unet"]["ensemble"]["members"]  # seed 0, 1, 2: the fixtures' order
    spec = importlib.util.spec_from_file_location("predict_pair", REPO / "scripts" / "predict" / "predict_pair.py")
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    assert members == stage.UNETS  # same order as the yearly stage: a float32 mean depends on it
    settings = P.release_models(members + ["lgbm_all_v2"], folder)
    device = torch.device("cpu")  # never the GPU, also on a machine that has one
    threads = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    try:
        used = torch.get_num_threads()
        models = {m: P.load_unet(settings[m]["path"], device) for m in members}
        unet = np.stack([P.ensemble_prob(x, models, settings, device) for x in fixtures["inputs"]])
        lgbm = np.stack([P.lgbm_prob(x, settings["lgbm_all_v2"]["path"]) for x in fixtures["inputs"]])
    finally:
        torch.set_num_threads(threads)
    where = f"{cpu_name()}, torch {torch.__version__}, {used} threads"
    return {"unet": unet, "lgbm": lgbm, "where": where}


def abs_diff(a, b):
    assert not np.isnan(a).any() and not np.isnan(b).any()  # a missing value fails the test
    return np.abs(a.astype("float64") - b.astype("float64"))


def side_changes(a, b):
    """Pixels on a different side of at least one threshold: p <= 0.25, p > 0.5, p >= 0.75."""
    differs = (a <= C.P_AFTER) != (b <= C.P_AFTER)
    differs |= (a > 0.5) != (b > 0.5)  # forest
    differs |= (a >= C.P_BEFORE) != (b >= C.P_BEFORE)
    return int(differs.sum())


def report(runner, name, value, limit, ok):
    print(f"{name}: {value} (limit {limit}) {'pass' if ok else 'FAIL'} [{runner['where']}]")


def test_side_changes_by_hand():
    a = np.array([0.25, 0.2501, 0.5, 0.5001, 0.75, 0.7499, 0.1, 0.2], "float32")
    b = np.array([0.2501, 0.25, 0.5001, 0.5, 0.7499, 0.75, 0.11, 0.8], "float32")
    # one change at each side of each threshold; 0.1 vs 0.11 none; 0.2 vs 0.8 crosses all three but counts once
    assert side_changes(a, b) == 7
    assert side_changes(a, a) == 0


def test_fixture_file_is_as_recorded(fixtures):
    unets = ["unet_all_seed0_v2", "unet_all_seed1_v2", "unet_all_seed2_v2"]
    arrays = [f"{m}_{d}" for d in ["gpu_fp16", "cpu_fp32"] for m in unets + ["unet_deployed"]] + ["lgbm_all_v2_cpu"]
    assert sorted(fixtures) == sorted(["offsets", "inputs"] + arrays)
    assert fixtures["offsets"].dtype == "int32" and fixtures["offsets"].tolist() == OFFSETS
    assert fixtures["inputs"].dtype == "float32" and fixtures["inputs"].shape == (4, 6, P.TILE, P.TILE)
    assert not np.isnan(fixtures["inputs"]).any()  # windows were drawn fully valid
    for name in arrays:
        assert fixtures[name].dtype == "float32" and fixtures[name].shape == (4, P.TILE, P.TILE), name
    for d in ["gpu_fp16", "cpu_fp32"]:  # the stored mean is the mean of the stored seeds of the same device
        mean = np.mean([fixtures[f"{m}_{d}"] for m in unets], axis=0)
        assert bool(np.array_equal(fixtures[f"unet_deployed_{d}"], mean)), d


def test_cpu_matches_the_laptop_cpu(fixtures, runner):
    worst = abs_diff(runner["unet"], fixtures["unet_deployed_cpu_fp32"]).max()
    report(runner, "U-Net mean, max |diff| vs laptop CPU", f"{worst:.3g}", MAX_ABS_CPU, worst <= MAX_ABS_CPU)
    assert worst <= MAX_ABS_CPU


# GPU and CPU results of the laptop are not compared on the laptop (pre-registered), so only on the Linux runner
@pytest.mark.skipif(sys.platform == "win32", reason="GPU-vs-CPU is not compared on the laptop")
def test_cpu_matches_the_laptop_gpu(fixtures, runner):
    gpu = fixtures["unet_deployed_gpu_fp16"]
    mean = abs_diff(runner["unet"], gpu).mean()
    changed = side_changes(runner["unet"], gpu)
    side_ok = changed * 1000 <= SIDE_PER_MILLE * gpu.size
    report(runner, "U-Net mean, mean |diff| vs laptop GPU", f"{mean:.3g}", MEAN_ABS_GPU, mean <= MEAN_ABS_GPU)
    limit = f"{gpu.size * SIDE_PER_MILLE // 1000} px = 0.1%"
    report(runner, "U-Net mean, pixels changing side vs laptop GPU", f"{changed} of {gpu.size} px", limit, side_ok)
    assert mean <= MEAN_ABS_GPU and side_ok


def test_lightgbm_matches_the_laptop(fixtures, runner):
    worst = abs_diff(runner["lgbm"], fixtures["lgbm_all_v2_cpu"]).max()
    report(runner, "LightGBM, max |diff| vs laptop", f"{worst:.3g}", MAX_ABS_LGBM, worst <= MAX_ABS_LGBM)
    assert worst <= MAX_ABS_LGBM
