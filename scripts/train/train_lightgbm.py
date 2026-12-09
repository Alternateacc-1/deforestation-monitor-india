"""Train the LightGBM pixel baseline (6 bands + NDVI, NBR, NDMI) with fixed settings.

Scored on the same test pixels as NDVI and the U-Net. For the CV folds the out-of-fold probabilities are merged
into one map per season in outputs/oof/.
"""

import json
import time

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import rasterio

from defmon import metrics as M
from defmon import tracking

SCHEMES = ["honest", "leaky_tiles", "leaky_overlap", "cv0", "cv1", "cv2", "cv3"]
N_TRAIN_PX = 300_000
SEED = 0
PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "random_state": SEED, "verbose": -1}
FEATURES = ["blue", "green", "red", "nir", "swir16", "swir22", "ndvi", "nbr", "ndmi"]

labels = M.load_labels()
feats = {}
for s in M.SEASONS:
    src = rasterio.open(M.ROOT / "data" / f"{M.AOI}_{s}_composite.tif")
    assert list(src.descriptions) == ["blue", "green", "red", "nir", "swir16", "swir22"]
    b = src.read()  # (6, H, W), NaN where no valid scene - LightGBM handles NaN itself
    red, nir, sw1, sw2 = b[2], b[3], b[4], b[5]
    idx = [(nir - red) / (nir + red), (nir - sw2) / (nir + sw2), (nir - sw1) / (nir + sw1)]
    feats[s] = np.concatenate([b, np.stack(idx)]).astype("float32")  # (9, H, W)

tracking.start("hasdeo_lgbm_v2")
(M.ROOT / "outputs" / "oof").mkdir(parents=True, exist_ok=True)
all_rows = []
oof = {s: np.full(labels[s].shape, np.nan, "float32") for s in M.SEASONS}  # filled fold by fold
for scheme in SCHEMES:
    t0 = time.time()
    masks = M.split_masks(scheme, labels["t1"].shape)
    # all labelled train pixels of both seasons, then a random subset
    X = np.concatenate([feats[s][:, masks[s]["train"] & (labels[s] != 255)].T for s in M.SEASONS])
    y = np.concatenate([labels[s][masks[s]["train"] & (labels[s] != 255)] for s in M.SEASONS])
    pick = np.random.default_rng(SEED).choice(len(y), size=min(N_TRAIN_PX, len(y)), replace=False)
    model = lgb.LGBMClassifier(**PARAMS).fit(X[pick], y[pick])
    del X, y

    # predict only the test pixels (fast), forest probability
    probs = {}
    for s in M.SEASONS:
        p = np.full(labels[s].shape, np.nan, "float32")
        t = masks[s]["test"]
        p[t] = model.predict_proba(feats[s][:, t].T)[:, 1]
        probs[s] = p
    if scheme.startswith("cv"):
        for s in M.SEASONS:
            t = masks[s]["test"]
            assert np.isnan(oof[s][t]).all(), "pixel already predicted by another fold"
            oof[s][t] = probs[s][t]

    rows = M.test_rows({s: probs[s] > 0.5 for s in M.SEASONS}, labels, masks, "lgbm", scheme)
    all_rows += rows
    pooled = [r for r in rows if r["season"] == "pooled" and r["subset"] == "all"][0]
    print(
        f"{scheme:14s} train px {len(pick):,}  test mIoU {pooled['miou']:.4f}, bal. acc {pooled['balanced_acc']:.4f}, "
        f"F1 forest {pooled['f1_forest']:.4f}, F1 non-forest {pooled['f1_nonforest']:.4f}  ({time.time() - t0:.0f} s)"
    )

    config = {
        "model": "lgbm",
        "scheme": scheme,
        "features": FEATURES,
        "train_px": int(len(pick)),
        "labels": "v2",
        **PARAMS,
    }
    gain = dict(zip(FEATURES, model.booster_.feature_importance("gain").round(1).tolist()))
    out_json = M.ROOT / "outputs" / "metrics" / f"lgbm_{scheme}_v2.json"
    out_json.write_text(json.dumps(M.clean_json({"config": config, "feature_gain": gain, "test": rows}), indent=1))
    with mlflow.start_run(run_name=f"lgbm_{scheme}_v2"):
        mlflow.log_params({k: str(v) for k, v in config.items()})
        mlflow.log_metrics(M.flat_metrics(rows))
        mlflow.log_artifact(str(out_json))

for s in M.SEASONS:
    print(f"lgbm OOF {s}: {100 * np.isfinite(oof[s]).mean():.2f}% of the grid predicted")
    M.save_map(oof[s], M.ROOT / "outputs" / "oof" / f"lgbm_cv_{s}_prob.tif")
pd.DataFrame(all_rows).to_csv(M.ROOT / "outputs" / "metrics_lgbm_v2.csv", index=False)
