"""Model loading for the released models: hash check, stats file, fixture windows, and the refactored predict code."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from defmon import predict as P
from defmon.paths import ROOT

REPO = Path(__file__).resolve().parents[1]  # the code under test, not the data root
UNETS = ["unet_all_seed0_v2", "unet_all_seed1_v2", "unet_all_seed2_v2"]


def load_script(rel_path):
    spec = importlib.util.spec_from_file_location(Path(rel_path).stem, REPO / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_metrics(folder):
    """Metrics files shaped like the real ones, including the local checkpoint path they hold."""
    folder.mkdir()
    for seed in range(3):
        config = {
            "scheme": "all",
            "seed": seed,
            "encoder": "resnet34",
            "bands": "red,green,blue,nir,swir16,swir22",
            "tile": 256,
            "labels": "v2",
            "band_mean": [0.07, 0.06, 0.04, 0.23, 0.22, 0.13],
            "band_std": [0.04, 0.02, 0.02, 0.04, 0.07, 0.06],
        }
        ckpt = f"D:\\work\\someone\\outputs\\models\\unet_all_seed{seed}_v2.pt"
        (folder / f"unet_all_seed{seed}_v2.json").write_text(json.dumps({"config": config, "checkpoint": ckpt}))
    lgbm = {"scheme": "all", "labels": "v2", "features": P.LGBM_FEATURES}
    (folder / "lgbm_all_v2.json").write_text(json.dumps({"config": lgbm}))
    ndvi = {"config": {"scheme": "all", "labels": "v2"}, "threshold": 0.43}
    (folder / "ndvi_all_v2.json").write_text(json.dumps(ndvi))


@pytest.fixture
def release(tmp_path):
    """A model folder with a stats file, 4 small stand-in model files and their hash list."""
    folder = tmp_path / "models"
    fake_metrics(tmp_path / "metrics")
    stats = load_script("scripts/train/make_model_stats.py").build(tmp_path / "metrics")
    folder.mkdir()
    (folder / P.STATS_FILE).write_text(json.dumps(stats))
    for name in ["unet_all_seed0_v2.pt", "unet_all_seed1_v2.pt", "unet_all_seed2_v2.pt", "lgbm_all_v2.txt"]:
        (folder / name).write_bytes(name.encode() * 100)
    hash_file = tmp_path / "models-v2.sha256"
    write_hash_list(folder, hash_file)
    return folder, hash_file


def write_hash_list(folder, hash_file):
    lines = [f"{P.sha256(p)}  {p.name}" for p in sorted(folder.iterdir())]
    hash_file.write_text("\n".join(lines) + "\n")


def test_hash_check_passes(release):
    folder, hash_file = release
    models = P.release_models(UNETS + ["lgbm_all_v2", "ndvi_all_v2"], folder, hash_file)
    assert models["unet_all_seed0_v2"]["path"] == folder / "unet_all_seed0_v2.pt"
    assert models["ndvi_all_v2"]["threshold"] == 0.43


def test_hash_check_fails_on_one_changed_byte(release):
    folder, hash_file = release
    path = folder / "unet_all_seed1_v2.pt"
    data = bytearray(path.read_bytes())
    data[50] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        P.release_models(UNETS, folder, hash_file)
    P.release_models(["lgbm_all_v2"], folder, hash_file)  # the other files still pass


def test_hash_check_fails_on_changed_stats(release):
    folder, hash_file = release
    stats_path = folder / P.STATS_FILE
    stats_path.write_text(stats_path.read_text().replace("0.43", "0.44"))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        P.release_models(["ndvi_all_v2"], folder, hash_file)


def test_hash_check_fails_on_missing_file(release):
    folder, hash_file = release
    (folder / "lgbm_all_v2.txt").unlink()
    with pytest.raises(FileNotFoundError, match="lgbm_all_v2.txt"):
        P.release_models(["lgbm_all_v2"], folder, hash_file)


def test_hash_check_fails_on_unlisted_file_or_missing_list(release, tmp_path):
    folder, hash_file = release
    hash_file.write_text("\n".join(line for line in hash_file.read_text().splitlines() if "seed2" not in line))
    with pytest.raises(ValueError, match="not listed"):
        P.release_models(UNETS, folder, hash_file)
    with pytest.raises(FileNotFoundError, match="hash list"):
        P.release_models(UNETS, folder, tmp_path / "missing.sha256")


def test_unknown_model_is_an_error(release):
    folder, hash_file = release
    with pytest.raises(ValueError, match="not a released model"):
        P.release_models(["unet_cv0_seed0_v2"], folder, hash_file)


def test_released_unets_only_as_ensemble(release):
    folder, hash_file = release
    with pytest.raises(ValueError, match="full ensemble"):
        P.release_models(["unet_all_seed0_v2"], folder, hash_file)
    with pytest.raises(ValueError, match="full ensemble"):
        P.release_models(UNETS[:2] + ["lgbm_all_v2"], folder, hash_file)
    P.release_models(UNETS[::-1], folder, hash_file)  # any order


def test_file_names_in_stats_must_be_plain(release):
    # a path in the stats file would load one file and check another
    folder, hash_file = release
    stats = json.loads((folder / P.STATS_FILE).read_text())
    stats["unet"]["models"]["unet_all_seed0_v2"]["file"] = "../unet_all_seed0_v2.pt"
    (folder / P.STATS_FILE).write_text(json.dumps(stats))
    write_hash_list(folder, hash_file)
    with pytest.raises(ValueError, match="plain file name"):
        P.release_models(UNETS, folder, hash_file)


def test_hash_list_lines_are_checked(tmp_path):
    digest = "ab" * 32
    path = tmp_path / "list.sha256"
    path.write_text(f"{digest}  a.pt\nabc  b.pt\n")
    with pytest.raises(ValueError, match="not a"):
        P.read_hash_list(path)
    path.write_text(f"{digest}  a.pt\n{digest}  a.pt\n")
    with pytest.raises(ValueError, match="listed twice"):
        P.read_hash_list(path)
    path.write_text(f"{digest.upper()} *a.pt\n", encoding="utf-8-sig")  # BOM, binary-mode star, upper case
    assert P.read_hash_list(path) == {"a.pt": digest}


def test_stats_file_holds_no_local_path(tmp_path):
    fake_metrics(tmp_path / "metrics")
    text = json.dumps(load_script("scripts/train/make_model_stats.py").build(tmp_path / "metrics"))
    assert not re.search(r"[A-Za-z]:[\\/]|\\|/home/|/Users/|someone", text)
    assert "band_mean" in text  # the numbers did get copied


def test_windows_are_valid_and_apart():
    pick_windows = load_script("scripts/predict/make_parity_fixtures.py").pick_windows
    valid = np.ones((1024, 1024), bool)
    valid[700, 300] = False  # every window holding this pixel must be skipped
    picks = pick_windows(valid)
    assert picks == [(256, 128), (128, 512), (640, 512), (768, 128)]  # the seeded draw, fixed
    for i, (r, c) in enumerate(picks):
        assert r % 128 == 0 and c % 128 == 0 and r + 256 <= 1024 and c + 256 <= 1024
        assert valid[r : r + 256, c : c + 256].all()
        for r2, c2 in picks[:i]:
            assert abs(r - r2) >= 256 or abs(c - c2) >= 256


def test_windows_of_the_real_composite():
    path = ROOT / "data" / "hasdeo_large_t2_composite.tif"
    if not path.is_file():
        pytest.skip("hasdeo_large t2 composite not on this machine")
    pick_windows = load_script("scripts/predict/make_parity_fixtures.py").pick_windows
    valid = ~np.isnan(P.load_composite(path)).any(axis=0)
    assert pick_windows(valid) == [(2176, 1536), (128, 2432), (2176, 128), (2176, 1024)]  # the published windows


def test_windows_stop_when_too_few():
    pick_windows = load_script("scripts/predict/make_parity_fixtures.py").pick_windows
    with pytest.raises(SystemExit, match="only 1"):
        pick_windows(np.ones((256, 384), bool))  # 2 candidates, and they overlap


def test_grid_must_be_covered_exactly():
    import torch

    with pytest.raises(ValueError, match="cover the grid"):
        P.unet_prob(np.zeros((6, 300, 256), "float32"), None, [0] * 6, [1] * 6, torch.device("cpu"))
    with pytest.raises(ValueError, match="smaller than 256"):
        P.unet_prob(np.zeros((6, 200, 256), "float32"), None, [0] * 6, [1] * 6, torch.device("cpu"))


def test_windows_are_placed_where_they_belong():
    # a "model" that returns its first input channel: overlapping windows then agree, so the result must be
    # exactly sigmoid(normalised red) at every pixel, whatever the overlap
    import torch

    rng = np.random.default_rng(2)
    bands = rng.uniform(0.01, 0.4, (6, 384, 512)).astype("float32")
    mean, std = [0.07, 0.06, 0.04, 0.23, 0.22, 0.13], [0.04, 0.02, 0.02, 0.04, 0.07, 0.06]
    prob = P.unet_prob(bands, lambda x: x[:, :1], mean, std, torch.device("cpu"))
    red = (bands[2] - np.float32(mean[0])) / np.float32(std[0])
    assert np.allclose(prob, 1 / (1 + np.exp(-red)), atol=1e-6)


def test_every_pixel_is_the_mean_of_its_windows():
    # a "model" that answers with the number of the window: each pixel must get the mean over the windows that
    # hold it (1 at the corners, 2 along the edges, 4 inside, at stride 128)
    import torch

    H, W = 384, 512
    seen = []

    def numbered(x):
        out = torch.zeros((x.shape[0], 1, 256, 256))
        for i in range(x.shape[0]):
            out[i] = len(seen)
            seen.append(len(seen))
        return out

    prob = P.unet_prob(np.zeros((6, H, W), "float32"), numbered, [0] * 6, [1] * 6, torch.device("cpu"))
    wins = [(r, c) for r in range(0, H - 255, 128) for c in range(0, W - 255, 128)]
    assert len(seen) == len(wins) == 2 * 3
    total, n = np.zeros((H, W)), np.zeros((H, W))
    for k, (r, c) in enumerate(wins):
        total[r : r + 256, c : c + 256] += 1 / (1 + np.exp(-k))
        n[r : r + 256, c : c + 256] += 1
    assert n.min() == 1 and n[0, 0] == 1 and n[0, 200] == 2 and n[200, 200] == 4
    assert np.allclose(prob, total / n, atol=1e-6)


def synthetic_bands():
    rng = np.random.default_rng(0)
    bands = rng.uniform(0.01, 0.4, (6, 256, 384)).astype("float32")
    bands[:, 10:20, 30:40] = np.nan
    return bands


# the Phase 1 predict_map.py code, kept here to check the refactored functions give the same numbers
def old_unet_prob(bands, model_path, mean, std):
    import segmentation_models_pytorch as smp
    import torch

    TILE, STRIDE, BAND_ORDER = 256, 128, [2, 1, 0, 3, 4, 5]
    H, W = bands.shape[1:]
    mean = np.array(mean, "float32")[:, None, None]
    std = np.array(std, "float32")[:, None, None]
    x_all = np.nan_to_num((bands[BAND_ORDER] - mean) / std, nan=0.0).astype("float32")
    dev = torch.device("cpu")
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=6, classes=1).to(dev)
    model.load_state_dict(torch.load(model_path, map_location=dev, weights_only=True))
    model.eval()
    starts_r = list(range(0, H - TILE + 1, STRIDE))
    starts_c = list(range(0, W - TILE + 1, STRIDE))
    wins = [(r0, c0) for r0 in starts_r for c0 in starts_c]
    prob_sum = np.zeros((H, W), "float32")
    n = np.zeros((H, W), "float32")
    with torch.no_grad():
        for i in range(0, len(wins), 16):
            chunk = wins[i : i + 16]
            x = torch.from_numpy(np.stack([x_all[:, r0 : r0 + TILE, c0 : c0 + TILE] for r0, c0 in chunk])).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                p = torch.sigmoid(model(x).float())[:, 0].cpu().numpy()
            for (r0, c0), pi in zip(chunk, p):
                prob_sum[r0 : r0 + TILE, c0 : c0 + TILE] += pi
                n[r0 : r0 + TILE, c0 : c0 + TILE] += 1
    return prob_sum / n


def old_lgbm_prob(bands, model_path):
    import lightgbm as lgb

    H, W = bands.shape[1:]
    booster = lgb.Booster(model_file=str(model_path))
    red, nir, sw1, sw2 = bands[2], bands[3], bands[4], bands[5]
    idx = [(nir - red) / (nir + red), (nir - sw2) / (nir + sw2), (nir - sw1) / (nir + sw1)]
    feats = np.concatenate([bands, np.stack(idx)]).astype("float32")
    return booster.predict(feats.reshape(9, -1).T).reshape(H, W).astype("float32")


def old_ndvi_pred(bands, threshold):
    ndvi = (bands[3] - bands[2]) / (bands[3] + bands[2])
    return np.where(np.isnan(ndvi), np.nan, ndvi > threshold).astype("float32")


def test_unet_prob_matches_old_code(tmp_path):
    import segmentation_models_pytorch as smp
    import torch

    torch.manual_seed(0)
    path = tmp_path / "unet.pt"
    torch.save(smp.Unet("resnet34", encoder_weights=None, in_channels=6, classes=1).state_dict(), path)
    bands = synthetic_bands()
    mean, std = [0.07, 0.06, 0.04, 0.23, 0.22, 0.13], [0.04, 0.02, 0.02, 0.04, 0.07, 0.06]
    dev = torch.device("cpu")
    new = P.unet_prob(bands, P.load_unet(path, dev), mean, std, dev)
    np.testing.assert_array_equal(new, old_unet_prob(bands, path, mean, std))


def test_ensemble_matches_old_code(tmp_path):
    # the yearly stage used to average the three seeds inline; the shared function must give the same bits
    import segmentation_models_pytorch as smp
    import torch

    torch.manual_seed(0)
    dev = torch.device("cpu")
    models, settings = {}, {}
    for seed in range(3):
        path = tmp_path / f"unet{seed}.pt"
        torch.save(smp.Unet("resnet34", encoder_weights=None, in_channels=6, classes=1).state_dict(), path)
        models[f"m{seed}"] = P.load_unet(path, dev)
        settings[f"m{seed}"] = {"mean": [0.07 + seed / 100] * 6, "std": [0.05] * 6}
    bands = synthetic_bands()
    probs = [P.unet_prob(bands, models[m], settings[m]["mean"], settings[m]["std"], dev) for m in models]
    old = np.mean(probs, axis=0).astype("float32")
    np.testing.assert_array_equal(P.ensemble_prob(bands, models, settings, dev), old)


def test_lgbm_and_ndvi_match_old_code(tmp_path):
    import lightgbm as lgb

    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (500, 9))
    booster = lgb.train({"objective": "binary", "num_leaves": 4, "verbose": -1}, lgb.Dataset(X, X[:, 3] > 0.5), 5)
    path = tmp_path / "lgbm.txt"
    booster.save_model(str(path))
    bands = synthetic_bands()
    np.testing.assert_array_equal(P.lgbm_prob(bands, path), old_lgbm_prob(bands, path))
    np.testing.assert_array_equal(P.ndvi_pred(bands, 0.43), old_ndvi_pred(bands, 0.43))


def test_phase1_switch_only_in_phase1_script():
    # the yearly pipeline must always use the released, hash-checked models
    files = [*REPO.glob("*.sh"), *(REPO / "scripts").rglob("*"), *(REPO / ".github").rglob("*")]
    files += [*(REPO / "docker").rglob("*"), *(REPO / "src").rglob("*")]
    files = [f for f in files if f.is_file() and f.suffix != ".pyc"]
    for token, allowed in [
        (b"--phase1", {"scripts/predict/predict_map.py", "scripts/predict/predict_singrauli_maps.sh"}),
        (b"phase1_models", {"scripts/predict/predict_map.py", "src/defmon/predict.py"}),
    ]:
        users = {f.relative_to(REPO).as_posix() for f in files if token in f.read_bytes()}
        assert users <= allowed, token


def test_yearly_run_uses_release_mode_only():
    annual = REPO / "scripts" / "annual_run.sh"
    text = annual.read_text("utf-8")  # must exist
    assert '"${MODEL_DIR:?' in text  # the released models, from an explicit folder
    assert "scripts/predict/predict_pair.py" in text and "--device" not in text  # CPU, the stage's default
    stages = sorted(set(re.findall(r"scripts/[\w/]+\.py", text)))
    assert len(stages) >= 7
    for path in stages:
        body = (REPO / path).read_text("utf-8")
        assert "phase1" not in body.lower() and "predict_singrauli_maps" not in body, path
    assert "phase1" not in text.lower() and "predict_singrauli_maps" not in text
    assert "release_models(UNETS" in (REPO / "scripts" / "predict" / "predict_pair.py").read_text("utf-8")


def test_options_cannot_be_abbreviated():
    # "--ph" would otherwise switch on --phase1 without the guard above seeing it
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    script = str(REPO / "scripts" / "predict" / "predict_map.py")
    run = subprocess.run(
        [sys.executable, script, "a", "t2", "x", "unet_x", "--ph"], cwd=REPO, env=env, capture_output=True, text=True
    )
    assert run.returncode == 2 and "unrecognized arguments: --ph" in run.stderr
