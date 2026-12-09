"""Stratified random sample of 50 forest + 50 non-forest points from a forest map, >= 100 m apart.

Only the planned counts are printed, no stratum sizes.
"""

import hashlib
import json
import sys

import numpy as np
import pandas as pd
import rioxarray
from rasterio.warp import transform

from defmon.paths import ROOT

AOI = sys.argv[1]
MAP_NAME = sys.argv[2] if len(sys.argv) > 2 else "unet_deployed"
SEASON = "t2"  # reference labels are t2 only
SEED = 42
N_PER_STRATUM = {1: 50, 0: 50}  # 1 = map forest (prob > 0.5), 0 = map non-forest
MIN_DIST = 100  # metres between any two points (any stratum)

map_path = ROOT / "outputs" / AOI / f"{AOI}_{SEASON}_{MAP_NAME}.tif"
da = rioxarray.open_rasterio(map_path)
prob = da.values[0]
assert np.isfinite(prob).all(), "stratifier map has NaN pixels"
stratum = (prob > 0.5).astype("uint8")  # same forest rule as everywhere else
xs, ys = da.x.values, da.y.values  # pixel centres in the grid's UTM crs
crs = da.rio.crs

rng = np.random.default_rng(SEED)
picked = []  # (row, col, stratum)
picked_xy = np.empty((0, 2))
rejected = {}  # pixels skipped by the 100 m rule, per stratum (only saved to the strata json, never printed)
for h, n in N_PER_STRATUM.items():
    rows, cols = np.nonzero(stratum == h)
    order = rng.permutation(len(rows))  # random order of all pixels in this stratum
    got = 0
    rejected[h] = 0
    for i in order:
        r, c = rows[i], cols[i]
        xy = np.array([xs[c], ys[r]])
        # skip a pixel closer than MIN_DIST to any point we already have
        if len(picked_xy) and np.min(np.hypot(*(picked_xy - xy).T)) < MIN_DIST:
            rejected[h] += 1
            continue
        picked.append((r, c, h))
        picked_xy = np.vstack([picked_xy, xy])
        got += 1
        if got == n:
            break
    # no count in the message: a failure only says that a stratum ran out
    assert got == n, "a stratum has too few pixels for the planned sample"

df = pd.DataFrame(picked, columns=["row", "col", "stratum"])
df["x"] = xs[df["col"]]
df["y"] = ys[df["row"]]
lon, lat = transform(crs, "EPSG:4326", df["x"].tolist(), df["y"].tolist())
df["lat"], df["lon"] = np.round(lat, 6), np.round(lon, 6)
# shuffle, so the point id (and the row order of the sheet) says nothing about the stratum. Uses the same rng: its
# state now depends on the stratum sizes, so the order can't be worked out from the code alone. (A fresh
# df.sample(random_state=SEED) would give the same id -> stratum pattern for any map.)
df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
df.insert(0, "point_id", np.arange(1, len(df) + 1))

key_path = ROOT / "data" / f"{AOI}_{SEASON}_refpoints_key.csv"
df.to_csv(key_path, index=False)
strata_path = ROOT / "data" / f"{AOI}_{SEASON}_refpoints_strata.json"
strata_path.write_text(
    json.dumps(
        {
            "map": map_path.relative_to(ROOT).as_posix(),
            "map_sha256": hashlib.sha256(map_path.read_bytes()).hexdigest(),
            "rule": "forest = probability > 0.5",
            "seed": SEED,
            "min_dist_m": MIN_DIST,
            "N_h": {str(h): int(np.sum(stratum == h)) for h in N_PER_STRATUM},
            "n_h": {str(h): n for h, n in N_PER_STRATUM.items()},
            "rejected_by_min_dist": {str(h): n for h, n in rejected.items()},
        },
        indent=1,
    )
)
blind = df[["point_id", "lat", "lon"]].copy()
blind["my_label"] = ""  # forest / non-forest / unsure
blind_path = ROOT / "outputs" / f"{AOI}_{SEASON}_refpoints_to_label.csv"
blind.to_csv(blind_path, index=False)

print(f"{N_PER_STRATUM[1]} + {N_PER_STRATUM[0]} points, min distance {MIN_DIST} m, seed {SEED}")
print(f"  key + strata (don't open before labelling): {key_path}, {strata_path}")
print(f"  blind sheet: {blind_path}")
