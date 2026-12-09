"""Report the strip and block-CV results on the v2 labels.

Merges the U-Net out-of-fold maps into one map per season, then prints one table for the strips and one for the folds.
"""

import json

import numpy as np
import pandas as pd
import rioxarray

from defmon import metrics as M

MODELS = {"ndvi": "ndvi_{scheme}_v2", "lgbm": "lgbm_{scheme}_v2", "unet": "unet_{scheme}_seed0_v2"}
STRIPS = ["honest", "leaky_tiles", "leaky_overlap"]
FOLDS = ["cv0", "cv1", "cv2", "cv3"]
COLS = ["miou", "balanced_acc", "iou_forest", "iou_nonforest", "f1_forest", "f1_nonforest", "overall_acc"]

# 1) U-Net OOF map: each fold run saved its quadrant, put the 4 together
for s in M.SEASONS:
    parts = [
        rioxarray.open_rasterio(M.ROOT / "outputs" / "oof" / f"unet_{f}_seed0_v2_{s}_prob.tif").values[0] for f in FOLDS
    ]
    have = np.stack([np.isfinite(p) for p in parts])
    assert (have.sum(0) <= 1).all(), "a pixel has predictions from two folds"
    oof = np.nansum(np.stack(parts), axis=0).astype("float32")
    oof[have.sum(0) == 0] = np.nan
    print(f"unet {s}: OOF covers {100 * have.any(0).mean():.2f}% of the grid")
    M.save_map(oof, M.ROOT / "outputs" / "oof" / f"unet_cv_{s}_prob.tif")

# 2) tables
rows = []
for model, pattern in MODELS.items():
    for scheme in STRIPS + FOLDS:
        d = json.loads((M.ROOT / "outputs" / "metrics" / f"{pattern.format(scheme=scheme)}.json").read_text())
        rows += [{**r, "model": model, "scheme": scheme} for r in d["test"]]
df = pd.DataFrame(rows)

# CV pooled over folds: add the confusion counts, then score
cv = df[df.scheme.isin(FOLDS)]
pooled_rows = []
for (model, season, subset), g in cv.groupby(["model", "season", "subset"], sort=False):
    c = {k: int(g[k].sum()) for k in ["tp", "fp", "fn", "tn"]}
    pooled_rows.append({"model": model, "scheme": "cv_all", "season": season, "subset": subset, **c, **M.scores(c)})
df = pd.concat([df, pd.DataFrame(pooled_rows)], ignore_index=True)
df.to_csv(M.ROOT / "outputs" / "metrics_strip_cv_v2.csv", index=False)


def show(title, t):
    print(f"\n{title}")
    print("| model | scheme | pixels | " + " | ".join(COLS) + " |")
    print("|---" * (3 + len(COLS)) + "|")
    for r in t.itertuples():
        print(f"| {r.model} | {r.scheme} | {r.pixels:,} | " + " | ".join(f"{getattr(r, c):.4f}" for c in COLS) + " |")


order = {"ndvi": 0, "lgbm": 1, "unet": 2}


def sel(schemes, season="pooled", subset="all"):
    return df[df.scheme.isin(schemes) & (df.season == season) & (df.subset == subset)].sort_values(
        ["scheme", "model"],
        key=lambda c: c.map(order) if c.name == "model" else c.map({s: i for i, s in enumerate(schemes)}),
    )


show("Table A - strips, test t1 + t2 pooled", sel(STRIPS))
show("Table B - CV out-of-fold, t1 + t2 pooled (cv_all = 4 folds added)", sel(["cv_all"] + FOLDS))
for season in M.SEASONS:
    show(f"per season {season}: strips + cv_all", sel(STRIPS + ["cv_all"], season))
for subset in ["dist_5_10km", "dist_10_pluskm", "no_water"]:
    show(f"{subset}, pooled", sel(["honest", "cv_all"], "pooled", subset))

# U-Net strips over seeds 0, 1, 2: mean, sample std, and the honest - leaky gaps
print("\nU-Net strips over seeds 0-2, test t1 + t2 pooled (mean +- sample std):")
seed_rows = []
for scheme in STRIPS:
    for seed in [0, 1, 2]:
        d = json.loads((M.ROOT / "outputs" / "metrics" / f"unet_{scheme}_seed{seed}_v2.json").read_text())
        r = [r for r in d["test"] if r["season"] == "pooled" and r["subset"] == "all"][0]
        seed_rows.append({"scheme": scheme, "seed": seed, "miou": r["miou"], "balanced_acc": r["balanced_acc"]})
sd = pd.DataFrame(seed_rows)
for scheme, g in sd.groupby("scheme", sort=False):
    print(
        f"  {scheme}: mIoU {g.miou.mean():.4f} +- {g.miou.std():.4f} (seeds {', '.join(f'{x:.4f}' for x in g.miou)}), "
        f"bal. acc {g.balanced_acc.mean():.4f} +- {g.balanced_acc.std():.4f}"
    )
m = sd.groupby("scheme").miou.mean()
print(
    f"  gap leaky_tiles - honest {m['leaky_tiles'] - m['honest']:.4f}, "
    f"leaky_overlap - honest {m['leaky_overlap'] - m['honest']:.4f}"
)
