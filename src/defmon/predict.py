"""Load the deployed models (after a sha256 check) and predict forest on a 6-band composite.

Release mode reads everything from MODEL_DIR: the model files and model_stats_v2.json (band mean / std, band and
feature order, NDVI threshold). Their sha256 must match models/models-v2.sha256, which is committed with this code.
Phase 1 mode reads outputs/metrics/<name>.json and outputs/models/ as the Phase 1 scripts did, with no hash check.
"""

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import rasterio

from defmon.paths import ROOT

FILE_BANDS = ["blue", "green", "red", "nir", "swir16", "swir22"]  # band order in every composite file
UNET_BANDS = ["red", "green", "blue", "nir", "swir16", "swir22"]  # order the U-Nets were trained with
INDEX_FORMULAS = {
    "ndvi": "(nir - red) / (nir + red)",
    "nbr": "(nir - swir22) / (nir + swir22)",
    "ndmi": "(nir - swir16) / (nir + swir16)",
}
LGBM_FEATURES = FILE_BANDS + list(INDEX_FORMULAS)  # same 9 features as fit_deployed_baselines.py
TILE, STRIDE = 256, 128
STATS_FILE = "model_stats_v2.json"
# expected hashes live next to the code, not under DEFMON_ROOT (which may point at a data folder)
HASH_FILE = Path(__file__).resolve().parents[2] / "models" / "models-v2.sha256"


def model_dir():
    """MODEL_DIR from the environment, else outputs/models under the root."""
    return Path(os.environ.get("MODEL_DIR", ROOT / "outputs" / "models"))


def load_composite(path):
    """(6, H, W) float32 reflectance in file order, NaN where no valid scene."""
    with rasterio.open(path) as src:
        assert list(src.descriptions) == FILE_BANDS, f"{path}: unexpected band names {src.descriptions}"
        return src.read()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def read_hash_list(path):
    """{file name: sha256} from a sha256sum-style file ("<hash>  <name>" per line)."""
    hashes = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():  # -sig: drops a BOM (PowerShell adds one)
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            raise ValueError(f"{path}: not a '<sha256>  <name>' line: {line!r}")
        name = parts[1].lstrip("*")  # "*" marks binary mode in sha256sum output
        if name in hashes:
            raise ValueError(f"{path}: {name} is listed twice")
        hashes[name] = parts[0].lower()
    return hashes


def verify_files(folder, names, hash_file=HASH_FILE):
    """Stop unless every named file in `folder` exists and has the sha256 listed for it in `hash_file`."""
    if not Path(hash_file).is_file():
        raise FileNotFoundError(f"hash list {hash_file} not found")
    expected = read_hash_list(hash_file)
    for name in names:
        if Path(name).name != name:
            raise ValueError(f"{name!r}: a plain file name is expected, not a path")
        path = Path(folder) / name
        if name not in expected:
            raise ValueError(f"{name} is not listed in {hash_file}")
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found (MODEL_DIR={folder})")
        got = sha256(path)
        if got != expected[name]:
            raise ValueError(f"sha256 mismatch for {path}: expected {expected[name]}, got {got}")


def load_stats(folder, hash_file=HASH_FILE):
    """model_stats_v2.json from `folder`, after its hash check."""
    verify_files(folder, [STATS_FILE], hash_file)
    stats = json.loads((Path(folder) / STATS_FILE).read_text())
    # the code below computes these itself, so the file must describe the same thing
    assert stats["release"] == "models-v2"
    assert stats["file_bands"] == FILE_BANDS and stats["unet"]["bands"] == UNET_BANDS
    assert stats["unet"]["tile"] == TILE and stats["unet"]["stride"] == STRIDE
    assert stats["lgbm"]["features"] == LGBM_FEATURES and stats["lgbm"]["indices"] == INDEX_FORMULAS
    assert stats["ndvi"]["formula"] == INDEX_FORMULAS["ndvi"]
    return stats


def release_models(names, folder=None, hash_file=HASH_FILE):
    """Settings of the released models `names`; every file they need is hash-checked first."""
    folder = Path(folder or model_dir())
    stats = load_stats(folder, hash_file)
    models = {}
    for name in names:
        if name in stats["unet"]["models"]:
            m = stats["unet"]["models"][name]
            models[name] = {"kind": "unet", "file": m["file"], "mean": m["band_mean"], "std": m["band_std"]}
        elif name in stats["lgbm"]["models"]:
            models[name] = {"kind": "lgbm", "file": stats["lgbm"]["models"][name]["file"]}
        elif name in stats["ndvi"]["models"]:
            models[name] = {"kind": "ndvi", "threshold": stats["ndvi"]["models"][name]["threshold"]}  # no file
        else:
            raise ValueError(f"{name} is not a released model (not in {folder / STATS_FILE})")
    # released U-Nets are only used together, as the ensemble the model card reports on
    unets = sorted(n for n in names if models[n]["kind"] == "unet")
    members = stats["unet"]["ensemble"]["members"]
    if unets and unets != sorted(members):
        raise ValueError(f"released U-Nets are used only as the full ensemble {members}, got {unets}")
    # the exact names from the stats file are checked, and the same names are loaded
    verify_files(folder, [m["file"] for m in models.values() if "file" in m], hash_file)
    for m in models.values():
        if "file" in m:
            m["path"] = folder / m["file"]
    return models


def phase1_models(names):
    """Settings as the Phase 1 scripts read them (outputs/metrics, outputs/models), no hash check.

    Returns the settings and the list of files read.
    """
    models, read = {}, []
    for name in names:
        if name.startswith("lgbm_"):
            models[name] = {"kind": "lgbm", "path": ROOT / "outputs" / "models" / f"{name}.txt"}
            read.append(models[name]["path"])
            continue
        meta = ROOT / "outputs" / "metrics" / f"{name}.json"
        d = json.loads(meta.read_text())
        read.append(meta)
        if name.startswith("unet_"):
            config = d["config"]
            # the seed-0 strip configs have no "labels" key; their file names say v2
            assert config["bands"] == ",".join(UNET_BANDS) and config.get("labels", "v2") == "v2"
            assert name.endswith("_v2")
            path = ROOT / "outputs" / "models" / f"{name}.pt"
            models[name] = {"kind": "unet", "path": path, "mean": config["band_mean"], "std": config["band_std"]}
            read.append(path)
        else:
            models[name] = {"kind": "ndvi", "threshold": d["threshold"]}
    return models, read


def pick_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_unet(path, device):
    import segmentation_models_pytorch as smp
    import torch

    model = smp.Unet("resnet34", encoder_weights=None, in_channels=6, classes=1).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


def unet_prob(bands, model, mean, std, device):
    """Forest probability of one U-Net on file-order bands (6, H, W).

    256 px windows at stride 128, overlaps averaged; fp16 autocast on the GPU, fp32 on the CPU.
    """
    import torch

    H, W = bands.shape[1:]
    if H < TILE or W < TILE:  # a real check, not an assert: python -O would drop an assert
        raise ValueError(f"windows must cover the grid exactly: grid {H} x {W} is smaller than {TILE} px")
    order = [FILE_BANDS.index(b) for b in UNET_BANDS]
    mean = np.array(mean, "float32")[:, None, None]
    std = np.array(std, "float32")[:, None, None]
    x_all = np.nan_to_num((bands[order] - mean) / std, nan=0.0).astype("float32")  # same as in training
    starts_r = list(range(0, H - TILE + 1, STRIDE))
    starts_c = list(range(0, W - TILE + 1, STRIDE))
    if starts_r[-1] + TILE != H or starts_c[-1] + TILE != W:
        raise ValueError("windows must cover the grid exactly")
    wins = [(r0, c0) for r0 in starts_r for c0 in starts_c]
    prob_sum = np.zeros((H, W), "float32")
    n = np.zeros((H, W), "float32")
    with torch.no_grad():
        for i in range(0, len(wins), 16):
            chunk = wins[i : i + 16]
            x = torch.from_numpy(np.stack([x_all[:, r0 : r0 + TILE, c0 : c0 + TILE] for r0, c0 in chunk])).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                p = torch.sigmoid(model(x).float())[:, 0].cpu().numpy()
            for (r0, c0), pi in zip(chunk, p):
                prob_sum[r0 : r0 + TILE, c0 : c0 + TILE] += pi
                n[r0 : r0 + TILE, c0 : c0 + TILE] += 1
    return prob_sum / n


def ensemble_prob(bands, models, settings, device):
    """Mean forest probability of the loaded U-Nets in `models` ({name: model}, used in this order).

    The yearly run and the parity tests both call this, so the tests check the code that makes the maps.
    """
    probs = [unet_prob(bands, models[m], settings[m]["mean"], settings[m]["std"], device) for m in models]
    return np.mean(probs, axis=0).astype("float32")


def index_bands(bands):
    """NDVI, NBR, NDMI (3, H, W) from file-order bands, in the input dtype."""
    red, nir, sw1, sw2 = bands[2], bands[3], bands[4], bands[5]
    return np.stack([(nir - red) / (nir + red), (nir - sw2) / (nir + sw2), (nir - sw1) / (nir + sw1)])


def lgbm_prob(bands, path):
    """LightGBM forest probability (H, W); NaN inputs are handled by LightGBM itself."""
    import lightgbm as lgb

    H, W = bands.shape[1:]
    booster = lgb.Booster(model_file=str(path))
    feats = np.concatenate([bands, index_bands(bands)]).astype("float32")
    return booster.predict(feats.reshape(9, -1).T).reshape(H, W).astype("float32")


def ndvi_pred(bands, threshold):
    """1 where NDVI > threshold, 0 elsewhere, NaN where NDVI is NaN."""
    ndvi = (bands[3] - bands[2]) / (bands[3] + bands[2])
    return np.where(np.isnan(ndvi), np.nan, ndvi > threshold).astype("float32")
