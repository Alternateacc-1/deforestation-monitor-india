"""Fit the NDVI threshold baseline (forest = NDVI > threshold) for each split scheme.

The threshold is tuned on val mean IoU and scored like the U-Net. CV folds have no val, so there it is tuned on train
pixels; their out-of-fold predictions go to outputs/oof/.
"""

import json

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import rasterio

from defmon import metrics as M
from defmon import tracking

SCHEMES = ["honest", "leaky_tiles", "leaky_overlap", "cv0", "cv1", "cv2", "cv3"]
THRESHOLDS = np.round(np.arange(-0.2, 1.0 + 1e-9, 0.005), 3)

labels = M.load_labels()
ndvi = {}
for s in M.SEASONS:
    src = rasterio.open(M.ROOT / "data" / f"{M.AOI}_{s}_composite.tif")
    assert src.descriptions[2] == "red" and src.descriptions[3] == "nir"
    red, nir = src.read(3), src.read(4)
    ndvi[s] = (nir - red) / (nir + red)

tracking.start("hasdeo_ndvi_baseline_v2")
(M.ROOT / "outputs" / "metrics").mkdir(parents=True, exist_ok=True)
all_rows = []
oof = {s: np.full(labels[s].shape, np.nan, "float32") for s in M.SEASONS}  # CV predictions
fig, ax = plt.subplots(figsize=(7, 4))
for scheme in SCHEMES:
    masks = M.split_masks(scheme, labels["t1"].shape)
    # tuning pixels of both seasons as flat arrays (val; CV folds have no val, so their train pixels), then sweep
    tune = "train" if scheme.startswith("cv") else "val"
    v_ndvi = np.concatenate([ndvi[s][masks[s][tune]] for s in M.SEASONS])
    v_lab = np.concatenate([labels[s][masks[s][tune]] for s in M.SEASONS])
    curve = [M.scores(M.counts(v_ndvi > t, v_lab))["miou"] for t in THRESHOLDS]
    best = float(THRESHOLDS[int(np.nanargmax(curve))])
    val = M.scores(M.counts(v_ndvi > best, v_lab))
    ax.plot(THRESHOLDS, curve, label=f"{scheme} (best {best:.3f})")

    preds = {s: ndvi[s] > best for s in M.SEASONS}
    if scheme.startswith("cv"):
        for s in M.SEASONS:
            t = masks[s]["test"]
            assert np.isnan(oof[s][t]).all(), "pixel already predicted by another fold"
            oof[s][t] = np.where(np.isnan(ndvi[s][t]), np.nan, preds[s][t])
    rows = M.test_rows(preds, labels, masks, "ndvi", scheme)
    all_rows += rows
    pooled = [r for r in rows if r["season"] == "pooled" and r["subset"] == "all"][0]
    print(
        f"{scheme:14s} threshold {best:.3f}  val mIoU {val['miou']:.3f}  ->  test mIoU {pooled['miou']:.3f}, "
        f"bal. acc {pooled['balanced_acc']:.3f}, F1 forest {pooled['f1_forest']:.3f}, "
        f"F1 non-forest {pooled['f1_nonforest']:.3f}"
    )

    out_json = M.ROOT / "outputs" / "metrics" / f"ndvi_{scheme}_v2.json"
    config = {
        "model": "ndvi",
        "scheme": scheme,
        "threshold_grid": "-0.2 to 1.0 step 0.005",
        "tuned_on": f"{tune} mean IoU, t1 + t2 pooled",
        "labels": "v2",
    }
    out_json.write_text(
        json.dumps(M.clean_json({"config": config, "threshold": best, "val": val, "test": rows}), indent=1)
    )
    with mlflow.start_run(run_name=f"ndvi_{scheme}_v2"):
        mlflow.log_params({**config, "threshold": best})
        mlflow.log_metrics({f"val_{k}": float(v) for k, v in val.items() if not np.isnan(v)})
        mlflow.log_metrics(M.flat_metrics(rows))
        mlflow.log_artifact(str(out_json))

ax.set_xlabel("NDVI threshold (forest = NDVI > threshold)")
ax.set_ylabel("tuning mean IoU (t1 + t2; val, CV: train)")
ax.legend()
fig.tight_layout()
fig.savefig(M.ROOT / "outputs" / "ndvi_val_curves_v2.png", dpi=110)
(M.ROOT / "outputs" / "oof").mkdir(parents=True, exist_ok=True)
for s in M.SEASONS:
    M.save_map(oof[s], M.ROOT / "outputs" / "oof" / f"ndvi_cv_{s}_pred.tif")
pd.DataFrame(all_rows).to_csv(M.ROOT / "outputs" / "metrics_ndvi_v2.csv", index=False)

table = pd.DataFrame(all_rows)
pd.set_option("display.width", 200)
cols = [
    "scheme",
    "season",
    "subset",
    "pixels",
    "forest_share",
    "miou",
    "balanced_acc",
    "f1_forest",
    "f1_nonforest",
    "iou_forest",
    "iou_nonforest",
    "overall_acc",
]
print("\ntest, all rows:")
print(table[cols].round(3).to_string(index=False))
