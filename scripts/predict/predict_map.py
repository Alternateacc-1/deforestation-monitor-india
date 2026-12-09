"""Apply models fitted on Hasdeo (U-Net ensemble, LightGBM, NDVI threshold) to the whole composite grid of an AOI.

Nothing is fitted, no labels are read and no scores are printed, so a hold-out map stays unseen until its points
are labelled.
"""

import json
import sys

import numpy as np
import rasterio
import rioxarray

from defmon.paths import ROOT

AOI, SEASON, OUT_NAME, MODELS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
TILE, STRIDE = 256, 128
BAND_ORDER = [2, 1, 0, 3, 4, 5]  # file is blue, green, red, nir, swir16, swir22; the U-Net takes red, green, blue first

comp_path = ROOT / "data" / f"{AOI}_{SEASON}_composite.tif"
with rasterio.open(comp_path) as src:
    assert list(src.descriptions) == ["blue", "green", "red", "nir", "swir16", "swir22"]
    bands = src.read()  # (6, H, W) reflectance, NaN where no valid scene
H, W = bands.shape[1:]


def unet_prob(name):
    import segmentation_models_pytorch as smp
    import torch

    config = json.loads((ROOT / "outputs" / "metrics" / f"{name}.json").read_text())["config"]
    # the seed-0 strip configs have no "labels" key; their file names say v2
    assert config["bands"] == "red,green,blue,nir,swir16,swir22" and config.get("labels", "v2") == "v2"
    assert name.endswith("_v2")
    mean = np.array(config["band_mean"], "float32")[:, None, None]
    std = np.array(config["band_std"], "float32")[:, None, None]
    x_all = np.nan_to_num((bands[BAND_ORDER] - mean) / std, nan=0.0).astype("float32")  # same as in training
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=6, classes=1).to(dev)
    model.load_state_dict(torch.load(ROOT / "outputs" / "models" / f"{name}.pt", map_location=dev, weights_only=True))
    model.eval()
    starts_r = list(range(0, H - TILE + 1, STRIDE))
    starts_c = list(range(0, W - TILE + 1, STRIDE))
    assert starts_r[-1] + TILE == H and starts_c[-1] + TILE == W, "windows must cover the grid exactly"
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


def lgbm_prob(name):
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(ROOT / "outputs" / "models" / f"{name}.txt"))
    red, nir, sw1, sw2 = bands[2], bands[3], bands[4], bands[5]
    idx = [(nir - red) / (nir + red), (nir - sw2) / (nir + sw2), (nir - sw1) / (nir + sw1)]
    feats = np.concatenate([bands, np.stack(idx)]).astype("float32")  # same 9 features as fit_deployed_baselines.py
    return booster.predict(feats.reshape(9, -1).T).reshape(H, W).astype("float32")


def ndvi_pred(name):
    threshold = json.loads((ROOT / "outputs" / "metrics" / f"{name}.json").read_text())["threshold"]
    ndvi = (bands[3] - bands[2]) / (bands[3] + bands[2])
    return np.where(np.isnan(ndvi), np.nan, ndvi > threshold).astype("float32")


if all(m.startswith("unet_") for m in MODELS):
    out = np.mean([unet_prob(m) for m in MODELS], axis=0)
elif MODELS == ["lgbm_all_v2"]:
    out = lgbm_prob(MODELS[0])
elif MODELS == ["ndvi_all_v2"]:
    out = ndvi_pred(MODELS[0])
else:
    raise SystemExit(f"unknown model list {MODELS}")

template = rioxarray.open_rasterio(comp_path).isel(band=[0])
template.attrs.pop("long_name", None)  # the composite's 6 band names don't fit a 1-band map
path = ROOT / "outputs" / AOI / f"{AOI}_{SEASON}_{OUT_NAME}.tif"
path.parent.mkdir(parents=True, exist_ok=True)
template.copy(data=out.astype("float32")[None]).rio.write_nodata(np.nan).rio.to_raster(path, driver="COG")
print(f"saved {path} ({len(MODELS)} model(s): {', '.join(MODELS)})")
