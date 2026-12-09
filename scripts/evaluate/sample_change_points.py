"""Draw the 80-point stratified random sample for the change map, >= 100 m apart.

Strata: change, stable forest, possible loss, other. Only the planned counts are printed; the little-change
fallbacks that were used go to the strata JSON.
"""

import hashlib
import json
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

from defmon.paths import ROOT

AOI = sys.argv[1]
SEED = 42
PLAN = {1: 32, 2: 16, 3: 16, 4: 16}  # change, stable forest, possible loss, other
NAMES = {1: "change", 2: "stable forest", 3: "possible loss", 4: "other"}
MIN_DIST = 100  # metres between any two points
MIN_DIST_CHANGE = 50  # fallback inside the change stratum only
MIN_PX_POSSIBLE = 2000  # smaller possible-loss stratum is merged into other

map_path = ROOT / "outputs" / "change" / f"{AOI}_strata.tif"
with rasterio.open(map_path) as src:
    strata = src.read(1)
    tf, crs = src.transform, src.crs
assert set(np.unique(strata).tolist()) <= set(PLAN), "unexpected stratum code"
assert tf.b == 0 and tf.d == 0 and crs.is_projected, "pixel-centre formula below needs a north-up grid in metres"

rng = np.random.default_rng(SEED)
picked = []  # (row, col, stratum)
fallbacks = {}
rejected = {}  # pixels skipped by the distance rule, per attempt (json only)


def draw(h, n, min_dist, others, attempt):
    # random pixels of stratum h, each >= min_dist from the points already drawn in this stratum and >= MIN_DIST
    # from the points of the other strata (others). Returns the points that fit (at most n).
    rows, cols = np.nonzero(strata == h)
    got, got_xy, skipped = [], np.empty((0, 2)), 0
    other_xy = np.array([[tf.c + (c + 0.5) * tf.a, tf.f + (r + 0.5) * tf.e] for r, c, _ in others]).reshape(-1, 2)
    for i in rng.permutation(len(rows)):
        r, c = rows[i], cols[i]
        xy = np.array([tf.c + (c + 0.5) * tf.a, tf.f + (r + 0.5) * tf.e])  # pixel centre, UTM metres
        if (len(got_xy) and np.min(np.hypot(*(got_xy - xy).T)) < min_dist) or (
            len(other_xy) and np.min(np.hypot(*(other_xy - xy).T)) < MIN_DIST
        ):
            skipped += 1
            continue
        got.append((r, c, h))
        got_xy = np.vstack([got_xy, xy])
        if len(got) == n:
            break
    rejected[attempt] = skipped
    return got


def share(missing, strata_left):
    # give `missing` points equally to the strata left, the remainder one by one in stratum order
    # (e.g. 17 missing over 3 strata -> +6, +6, +5)
    for k, h in enumerate(strata_left):
        PLAN[h] += missing // len(strata_left) + (1 if k < missing % len(strata_left) else 0)


# possible loss too small -> merged into other before sampling
if np.sum(strata == 3) < MIN_PX_POSSIBLE:
    strata[strata == 3] = 4
    PLAN[4] += PLAN.pop(3)
    fallbacks["possible_loss"] = f"merged into other (< {MIN_PX_POSSIBLE} px)"

# 1) change stratum first, so stable points near patches cannot block change pixels
n_change = PLAN[1]
got = []
if not np.any(strata == 1):
    fallbacks["change"] = "no change mapped"
else:
    got = draw(1, n_change, MIN_DIST, [], "1_100m")
    if len(got) < n_change:
        got = draw(1, n_change, MIN_DIST_CHANGE, [], "1_50m")
        fallbacks["change"] = f"{MIN_DIST_CHANGE} m inside the change stratum"
if len(got) < n_change:
    if np.any(strata == 1):
        fallbacks["change_short"] = f"{len(got)} of {n_change} fit, rest shared equally"
    share(n_change - len(got), [h for h in PLAN if h != 1])
    PLAN[1] = len(got)
picked += got

# 2) stable forest
got = draw(2, PLAN[2], MIN_DIST, picked, "2")
assert len(got) == PLAN[2], "stable forest has too few pixels for the planned sample"
picked += got

# 3) possible loss: merged into other if its planned points (16 + any share from a change shortfall) do not fit
if 3 in PLAN:
    got = draw(3, PLAN[3], MIN_DIST, picked, "3")
    if len(got) < PLAN[3]:
        strata[strata == 3] = 4
        PLAN[4] += PLAN.pop(3)
        fallbacks["possible_loss"] = "merged into other (points did not fit)"
        rejected["3_failed_attempt"] = rejected.pop("3")
    else:
        picked += got

# 4) other
got = draw(4, PLAN[4], MIN_DIST, picked, "4")
assert len(got) == PLAN[4], "other has too few pixels for the planned sample"
picked += got
assert len(picked) == 80

df = pd.DataFrame(picked, columns=["row", "col", "stratum"])
df["x"] = tf.c + (df["col"] + 0.5) * tf.a
df["y"] = tf.f + (df["row"] + 0.5) * tf.e
lon, lat = transform(crs, "EPSG:4326", df["x"].tolist(), df["y"].tolist())
df["lat"], df["lon"] = np.round(lat, 6), np.round(lon, 6)
# shuffle with the same rng (its state now depends on the strata, so the id order can't be worked out from code)
df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
df.insert(0, "point_id", np.arange(1, len(df) + 1))

key_path = ROOT / "data" / f"{AOI}_change_refpoints_key.csv"
df.to_csv(key_path, index=False)
strata_path = ROOT / "data" / f"{AOI}_change_refpoints_strata.json"
strata_path.write_text(
    json.dumps(
        {
            "map": map_path.relative_to(ROOT).as_posix(),
            "map_sha256": hashlib.sha256(map_path.read_bytes()).hexdigest(),
            "strata": {str(h): NAMES[h] for h in PLAN},
            "seed": SEED,
            "min_dist_m": MIN_DIST,
            "N_h": {str(h): int(np.sum(strata == h)) for h in PLAN},  # after any merge
            "n_h": {str(h): n for h, n in PLAN.items()},
            "fallbacks": fallbacks,
            "rejected_by_min_dist": rejected,
        },
        indent=1,
    )
)
blind = df[["point_id", "lat", "lon"]].copy()
blind["my_label_t1"] = ""  # forest / non-forest / unsure
blind["my_label_t2"] = ""
blind["small_clearing"] = ""  # ticked = cleared patch clearly smaller than ~1 ha
blind_path = ROOT / "outputs" / f"{AOI}_change_refpoints_to_label.csv"
blind.to_csv(blind_path, index=False)

print(f"80 points (planned 32 / 16 / 16 / 16), min distance {MIN_DIST} m, seed {SEED}")
print(f"  key + strata (don't open before labelling): {key_path}, {strata_path}")
print(f"  blind sheet: {blind_path}")
