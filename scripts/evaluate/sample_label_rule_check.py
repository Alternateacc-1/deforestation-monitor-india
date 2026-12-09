"""Draw the points for checking the stricter label rule.

20 pixels the rule would add as non-forest, mixed with 20 old forest and 20 old non-forest pixels.
"""

import numpy as np
import pandas as pd
import rioxarray
from rasterio.warp import transform

from defmon.paths import ROOT

AOI = "hasdeo_large"
SEASON = "t2"
SEED = 42
N_PER_GROUP = 20
MIN_DIST = 100  # metres between any two points
NONFOREST_MAX = 0.2  # same threshold as build_labels.py
WC_TREE = 10

# first-rule labels (build_labels.py --rule v1): the pixels the stricter rule adds are still "ignore" there
lab_da = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_{SEASON}_labels_v1.tif")
label = lab_da.values[0]
dw_da = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_{SEASON}_dw_trees.tif")
wc_da = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_worldcover2021.tif")
hl_da = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_hansen_lossyear.tif")
# all layers must be on the label grid
for da in [dw_da, wc_da, hl_da]:
    assert da.rio.transform() == lab_da.rio.transform() and da.shape == lab_da.shape
dw, wc, hl = dw_da.values[0], wc_da.values[0], hl_da.values[0]
xs, ys = lab_da.x.values, lab_da.y.values  # pixel centres in UTM 44N
crs = lab_da.rio.crs

groups = {
    "added": (label == 255)
    & (dw < NONFOREST_MAX)
    & (wc == WC_TREE)
    & (hl == 0),  # hl 0 = no loss, 255 = outside source
    "old_forest": label == 1,
    "old_nonforest": label == 0,
}

rng = np.random.default_rng(SEED)
picked = []  # (row, col, group)
picked_xy = np.empty((0, 2))
for name, mask in groups.items():
    rows, cols = np.nonzero(mask)
    order = rng.permutation(len(rows))
    got = 0
    for i in order:
        r, c = rows[i], cols[i]
        xy = np.array([xs[c], ys[r]])
        # skip if closer than MIN_DIST to any point we already have (any group)
        if len(picked_xy) and np.min(np.hypot(*(picked_xy - xy).T)) < MIN_DIST:
            continue
        picked.append((r, c, name))
        picked_xy = np.vstack([picked_xy, xy])
        got += 1
        if got == N_PER_GROUP:
            break
    print(f"{name}: {got} points (pool {mask.sum():,} px)")

df = pd.DataFrame(picked, columns=["row", "col", "group"])
df["label_old"] = label[df["row"], df["col"]]
df["x"] = xs[df["col"]]
df["y"] = ys[df["row"]]
df["lon"], df["lat"] = transform(crs, "EPSG:4326", df["x"].tolist(), df["y"].tolist())
df["dw_trees"] = dw[df["row"], df["col"]].round(3)
df["worldcover"] = wc[df["row"], df["col"]]
df["hansen_lossyear"] = hl[df["row"], df["col"]]
# shuffle so the point id says nothing about the group
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
df.insert(0, "point_id", np.arange(1, len(df) + 1))
df["lat"] = df["lat"].round(6)
df["lon"] = df["lon"].round(6)

key_path = ROOT / "data" / f"{AOI}_{SEASON}_rulecheck_key.csv"
df.to_csv(key_path, index=False)
blind = df[["point_id", "lat", "lon"]].copy()
blind["my_label"] = ""  # forest / non-forest / unsure
blind_path = ROOT / "outputs" / f"{AOI}_{SEASON}_rulecheck_to_label.csv"
blind.to_csv(blind_path, index=False)

print(f"total {len(df)} points, min distance {MIN_DIST} m, seed {SEED}")
print(f"  key (has groups, don't open): {key_path}")
print(f"  blind sheet: {blind_path}")
