"""4-fold spatial block CV for hasdeo_large: 2 x 2 quadrants of the 11 x 11 tile grid.

Each fold tests one quadrant, leaves a 2-tile (5.12 km) buffer unused and trains on windows from the remaining
tiles.
"""

import numpy as np
import pandas as pd
import rioxarray
from scipy.ndimage import binary_dilation

from defmon.paths import ROOT

AOI = "hasdeo_large"
SEASONS = ["t1", "t2"]
TILE = 256
STRIDE = 128
MIN_LABELLED = 0.2  # same as make_splits.py
BUFFER_TILES = 2  # same gap as the honest split
SPLIT_AT = 6  # quadrants split at tile row / col 6

labels = {s: rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_{s}_labels.tif").values[0] for s in SEASONS}
H, W = labels["t1"].shape
assert H == W == 11 * TILE
n = H // TILE

quadrant = np.zeros((n, n), int)  # which fold each tile is test in
quadrant[:SPLIT_AT, SPLIT_AT:] = 1
quadrant[SPLIT_AT:, :SPLIT_AT] = 2
quadrant[SPLIT_AT:, SPLIT_AT:] = 3

tile_rows, win_rows = [], []
for k in range(4):
    test = quadrant == k
    size = 2 * BUFFER_TILES + 1
    buffer = binary_dilation(test, np.ones((size, size), bool)) & ~test  # Chebyshev distance <= 2 tiles
    train = ~test & ~buffer
    for tr in range(n):
        for tc in range(n):
            role = "test" if test[tr, tc] else "buffer" if buffer[tr, tc] else "train"
            tile_rows.append({"fold": k, "tile_row": tr, "tile_col": tc, "role": role})
    # train windows: every stride-128 window whose pixels all lie in train tiles
    train_px = np.kron(train, np.ones((TILE, TILE), bool))
    for r0 in range(0, H - TILE + 1, STRIDE):
        for c0 in range(0, W - TILE + 1, STRIDE):
            if not train_px[r0 : r0 + TILE, c0 : c0 + TILE].all():
                continue
            for s in SEASONS:
                lab = labels[s][r0 : r0 + TILE, c0 : c0 + TILE]
                labelled = float(np.mean(lab != 255))
                win_rows.append(
                    {
                        "fold": k,
                        "season": s,
                        "row_off": r0,
                        "col_off": c0,
                        "size": TILE,
                        "labelled_frac": round(labelled, 4),
                        "keep": labelled >= MIN_LABELLED,
                    }
                )
    print(f"fold {k}: test {test.sum()} tiles, buffer {buffer.sum()}, train {train.sum()} tiles")

tiles = pd.DataFrame(tile_rows)
wins = pd.DataFrame(win_rows)
# every tile is test in exactly one fold
assert (tiles[tiles.role == "test"].groupby(["tile_row", "tile_col"]).size() == 1).all()
assert len(tiles[tiles.role == "test"]) == n * n
tiles.to_csv(ROOT / "data" / f"{AOI}_cv_tiles.csv", index=False)
wins.to_csv(ROOT / "data" / f"{AOI}_cv_folds.csv", index=False)

for (k, s), g in wins.groupby(["fold", "season"]):
    kept = g[g.keep]
    print(f"  fold {k} {s}: {len(g)} train windows, {len(kept)} kept (>= 20% labelled)")
print(f"saved data/{AOI}_cv_tiles.csv and data/{AOI}_cv_folds.csv")
