"""LightGBM and an NDVI threshold fitted on all of Hasdeo: the baselines that are applied to Singrauli.

It first refits the honest-strip LightGBM and checks its test counts against the saved metrics, so the recipe is
the one in train_lightgbm.py.
"""

import json

import lightgbm as lgb
import numpy as np
import rasterio

from defmon import metrics as M

# same settings as train_lightgbm.py and fit_ndvi_threshold.py
N_TRAIN_PX = 300_000
SEED = 0
PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "random_state": SEED, "verbose": -1}
FEATURES = ["blue", "green", "red", "nir", "swir16", "swir22", "ndvi", "nbr", "ndmi"]
THRESHOLDS = np.round(np.arange(-0.2, 1.0 + 1e-9, 0.005), 3)

labels = M.load_labels()
feats = {}
for s in M.SEASONS:
    src = rasterio.open(M.ROOT / "data" / f"{M.AOI}_{s}_composite.tif")
    assert list(src.descriptions) == ["blue", "green", "red", "nir", "swir16", "swir22"]
    b = src.read()  # (6, H, W), NaN where no valid scene - LightGBM handles NaN itself
    red, nir, sw1, sw2 = b[2], b[3], b[4], b[5]
    idx = [(nir - red) / (nir + red), (nir - sw2) / (nir + sw2), (nir - sw1) / (nir + sw1)]
    feats[s] = np.concatenate([b, np.stack(idx)]).astype("float32")  # (9, H, W)


def fit_lgbm(masks):
    # all labelled train pixels of both seasons, then a random subset (as in train_lightgbm.py)
    X = np.concatenate([feats[s][:, masks[s]["train"] & (labels[s] != 255)].T for s in M.SEASONS])
    y = np.concatenate([labels[s][masks[s]["train"] & (labels[s] != 255)] for s in M.SEASONS])
    pick = np.random.default_rng(SEED).choice(len(y), size=min(N_TRAIN_PX, len(y)), replace=False)
    return lgb.LGBMClassifier(**PARAMS).fit(X[pick], y[pick]), len(pick), len(y)


# 1) reproduce the honest-strip LightGBM
masks = M.split_masks("honest", labels["t1"].shape)
model, _, _ = fit_lgbm(masks)
probs = {}
for s in M.SEASONS:
    p = np.full(labels[s].shape, np.nan, "float32")
    t = masks[s]["test"]
    p[t] = model.predict_proba(feats[s][:, t].T)[:, 1]
    probs[s] = p
rows = M.test_rows({s: probs[s] > 0.5 for s in M.SEASONS}, labels, masks, "lgbm", "honest")
saved = json.loads((M.ROOT / "outputs" / "metrics" / "lgbm_honest_v2.json").read_text())["test"]


def key(r):
    return (r["season"], r["subset"], r["tp"], r["fp"], r["fn"], r["tn"])


assert [key(r) for r in rows] == [key(r) for r in saved], "refit does not reproduce lgbm_honest_v2.json"
print(f"check passed: refit honest LightGBM gives the same test counts as lgbm_honest_v2.json in all {len(rows)} rows")
del model, probs

# 2) LightGBM on all of Hasdeo
masks = M.split_masks("all", labels["t1"].shape)
model, n_used, n_avail = fit_lgbm(masks)
(M.ROOT / "outputs" / "models").mkdir(parents=True, exist_ok=True)
model.booster_.save_model(str(M.ROOT / "outputs" / "models" / "lgbm_all_v2.txt"))
config = {
    "model": "lgbm",
    "scheme": "all",
    "features": FEATURES,
    "train_px": n_used,
    "labelled_px_available": n_avail,
    "labels": "v2",
    "threshold": 0.5,
    **PARAMS,
}
(M.ROOT / "outputs" / "metrics" / "lgbm_all_v2.json").write_text(json.dumps({"config": config}, indent=1))
print(f"lgbm all: {n_used:,} of {n_avail:,} labelled train px used, saved outputs/models/lgbm_all_v2.txt")

# 3) NDVI threshold on the same pixels (all labelled px inside the windows, both seasons)
ndvi = np.concatenate([feats[s][6][masks[s]["train"]] for s in M.SEASONS])
lab = np.concatenate([labels[s][masks[s]["train"]] for s in M.SEASONS])
curve = [M.scores(M.counts(ndvi > t, lab))["miou"] for t in THRESHOLDS]
best = float(THRESHOLDS[int(np.nanargmax(curve))])
config = {
    "model": "ndvi",
    "scheme": "all",
    "threshold_grid": "-0.2 to 1.0 step 0.005",
    "tuned_on": "all Hasdeo labelled px in the scheme-all windows, mean IoU, t1 + t2 pooled",
    "labels": "v2",
}
(M.ROOT / "outputs" / "metrics" / "ndvi_all_v2.json").write_text(
    json.dumps({"config": config, "threshold": best}, indent=1)
)
print(f"ndvi all: threshold {best:.3f} (tuning mean IoU {max(curve):.4f}), saved outputs/metrics/ndvi_all_v2.json")
