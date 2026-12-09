"""Split the grid into train / val / test windows three ways.

Honest strips with 5.12 km gaps, random tiles and random overlapping windows. t1 and t2 of the same place are always
in the same split.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray
from matplotlib.patches import Rectangle
from scipy.ndimage import distance_transform_edt

from defmon.paths import ROOT

AOI = sys.argv[1] if len(sys.argv) > 1 else "hasdeo_large"
SEASONS = ["t1", "t2"]
TILE = 256
STRIDE = 128  # train windows (honest) and the leaky_overlap windows
MIN_LABELLED = 0.2  # drop a sample (per season) with less than 20% labelled pixels
GAP_TILES = 2  # gap between train and val/test, and between val and test (2 tiles = 5.12 km)
SEED = 42
WC_WATER = 80
SPLITS = {0: "train", 1: "val", 2: "test"}

labels = {s: rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_{s}_labels.tif").values[0] for s in SEASONS}
wc = rioxarray.open_rasterio(ROOT / "data" / f"{AOI}_worldcover2021.tif").values[0]
H, W = wc.shape
assert H == W == 11 * TILE, "layout below is written for an 11 x 11 tile grid"
n = H // TILE

# honest layout in tile units, val/test strip at the south: 0 train, 1 val, 2 test, -1 gap
#   rows 0-5 train (66 tiles), rows 6-7 gap, rows 8-10: cols 0-3 val (12), cols 4-5 gap, cols 6-10 test (15)
base = np.zeros((n, n), dtype=int)
base[6:8, :] = -1
base[8:, 0:4] = 1
base[8:, 4:6] = -1
base[8:, 6:] = 2
assert GAP_TILES == 2  # the layout above is drawn for a 2-tile gap
# np.rot90 turns it counter-clockwise: k=1 puts the strip east, k=2 north, k=3 west
layouts = {name: np.rot90(base, k) for k, name in enumerate(["south", "east", "north", "west"])}


def shares(mask_rows_cols):
    # class / water shares over a set of pixels (boolean mask), per season
    out = {}
    for s in SEASONS:
        lab = labels[s][mask_rows_cols]
        out[f"{s}_forest"] = 100 * np.mean(lab == 1)
        out[f"{s}_nonforest"] = 100 * np.mean(lab == 0)
        out[f"{s}_ignore"] = 100 * np.mean(lab == 255)
    out["water"] = 100 * np.mean(wc[mask_rows_cols] == WC_WATER)
    return out


# pick the orientation from label statistics only: val and test each as close as possible to the whole grid
overall = shares(np.ones((H, W), bool))
rows = []
for name, lay in layouts.items():
    px = np.kron(lay, np.ones((TILE, TILE), int))  # layout at pixel level
    score = 0
    for code in [1, 2]:
        st = shares(px == code)
        score += sum(abs(st[k] - overall[k]) for k in st if k != "water")
        rows.append({"orientation": name, "split": SPLITS[code], **st})
    rows[-1]["score"] = rows[-2]["score"] = score
cand = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("whole grid: " + ", ".join(f"{k} {v:.1f}%" for k, v in overall.items()))
print(
    "candidate val/test strips (% of strip pixels; "
    "score = sum of |share - whole grid| over val and test, t1 and t2, lower is better):"
)
print(cand.round(1).to_string(index=False))
best = cand.groupby("orientation")["score"].first().idxmin()
print(f"chosen orientation: {best}")
layout = layouts[best].copy()
# swap val and test (decided on label stats only): with "west" the test block came out 92% forest and val 52%.
# Test is what gets reported, so it gets the balanced block.
SWAP_VAL_TEST = True
if SWAP_VAL_TEST:
    layout = np.where(layout == 1, 2, np.where(layout == 2, 1, layout))
    print("val and test swapped")
# leaky splits use the same train / val / test shares as the honest tiles (66 train of 93 used)
used = layout[layout >= 0]
SHARES = [np.mean(used == k) for k in (0, 1, 2)]
print("split shares (train / val / test): " + " / ".join(f"{100 * x:.1f}%" for x in SHARES))


def tiles_covered(r0, c0):
    # tile cells a 256 px window at pixel offset (r0, c0) touches
    return layout[r0 // TILE : (r0 + TILE - 1) // TILE + 1, c0 // TILE : (c0 + TILE - 1) // TILE + 1]


samples = []  # (scheme, row_off, col_off, split code)
# honest: train = stride-128 windows fully inside train tiles, val / test = the fixed tiles
for r0 in range(0, H - TILE + 1, STRIDE):
    for c0 in range(0, W - TILE + 1, STRIDE):
        if np.all(tiles_covered(r0, c0) == 0):
            samples.append(("honest", r0, c0, 0))
for tr in range(n):
    for tc in range(n):
        if layout[tr, tc] in (1, 2):
            samples.append(("honest", tr * TILE, tc * TILE, layout[tr, tc]))

rng = np.random.default_rng(SEED)
for scheme, step in [("leaky_tiles", TILE), ("leaky_overlap", STRIDE)]:
    offs = [(r0, c0) for r0 in range(0, H - TILE + 1, step) for c0 in range(0, W - TILE + 1, step)]
    k_train = round(SHARES[0] * len(offs))
    k_val = round(SHARES[1] * len(offs))
    order = rng.permutation(len(offs))
    for rank, i in enumerate(order):
        code = 0 if rank < k_train else (1 if rank < k_train + k_val else 2)
        samples.append((scheme, *offs[i], code))

# per-sample, per-season stats
records = []
for sid, (scheme, r0, c0, code) in enumerate(samples):
    wc_win = wc[r0 : r0 + TILE, c0 : c0 + TILE]
    for s in SEASONS:
        lab = labels[s][r0 : r0 + TILE, c0 : c0 + TILE]
        labelled = np.mean(lab != 255)
        records.append(
            {
                "scheme": scheme,
                "sample_id": sid,
                "row_off": r0,
                "col_off": c0,
                "size": TILE,
                "split": SPLITS[code],
                "season": s,
                "labelled_frac": round(float(labelled), 4),
                "forest_frac": round(float(np.mean(lab == 1)), 4),
                "nonforest_frac": round(float(np.mean(lab == 0)), 4),
                "water_frac": round(float(np.mean(wc_win == WC_WATER)), 4),
                "keep": bool(labelled >= MIN_LABELLED),
            }
        )
df = pd.DataFrame(records)
df.insert(0, "orientation", best)  # honest layout used (same for every row, for the record)
out_csv = ROOT / "data" / f"{AOI}_splits.csv"
df.to_csv(out_csv, index=False)


def split_mask(scheme, split, season):
    # pixels covered by the kept samples of one split
    m = np.zeros((H, W), bool)
    for r in df[(df.scheme == scheme) & (df.split == split) & (df.season == season) & df.keep].itertuples():
        m[r.row_off : r.row_off + TILE, r.col_off : r.col_off + TILE] = True
    return m


print("\nper scheme / split / season (kept samples only; forest / non-forest = % of labelled pixels):")
summary = []
for (scheme, split, season), g in df.groupby(["scheme", "split", "season"], sort=False):
    k = g[g.keep]
    lab_px = (k.labelled_frac * TILE * TILE).sum()
    summary.append(
        {
            "scheme": scheme,
            "split": split,
            "season": season,
            "samples": len(g),
            "kept": len(k),
            "labelled_px": int(lab_px),
            "forest_%": 100 * (k.forest_frac * TILE * TILE).sum() / max(lab_px, 1),
            "nonforest_%": 100 * (k.nonforest_frac * TILE * TILE).sum() / max(lab_px, 1),
            "water_%": 100 * k.water_frac.mean() if len(k) else 0,
        }
    )
print(pd.DataFrame(summary).round(1).to_string(index=False))

print("\nleak checks (t2, kept samples):")
for scheme in ["honest", "leaky_tiles", "leaky_overlap"]:
    tr, va, te = (split_mask(scheme, sp, "t2") for sp in ["train", "val", "test"])
    # distance (pixel centre to pixel centre, in m) from each pixel to the nearest val/test pixel
    d_to_vt = distance_transform_edt(~(va | te)) * 10
    d_to_test = distance_transform_edt(~te) * 10
    gap_train = d_to_vt[tr & ~(va | te)].min() if (tr & ~(va | te)).any() else np.nan
    gap_val_test = d_to_test[va & ~te].min() if (va & ~te).any() else np.nan
    test_in_train = 100 * np.mean(tr[te]) if te.any() else np.nan
    print(
        f"  {scheme}: min train -> val/test distance {gap_train:.0f} m, min val -> test {gap_val_test:.0f} m, "
        f"test pixels also inside a train sample {test_in_train:.1f}%"
    )
    if scheme == "honest":
        assert gap_train >= GAP_TILES * TILE * 10 and gap_val_test >= GAP_TILES * TILE * 10, "honest gap too small"

# picture: kept t2 samples over the t2 true colour
img = plt.imread(ROOT / "outputs" / f"{AOI}_t2_truecolor.png")
colors = {"train": "#1f78b4", "val": "#ff7f00", "test": "#e31a1c"}
fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
for ax, scheme in zip(axes, ["honest", "leaky_tiles", "leaky_overlap"]):
    ax.imshow(img)
    k = df[(df.scheme == scheme) & (df.season == "t2") & df.keep]
    for r in k.itertuples():
        if scheme == "leaky_overlap":  # windows overlap, so draw centres only
            ax.plot(r.col_off + TILE / 2, r.row_off + TILE / 2, "o", ms=3, color=colors[r.split])
        else:
            ax.add_patch(Rectangle((r.col_off, r.row_off), TILE, TILE, fill=False, lw=1.2, ec=colors[r.split]))
    ax.set_title(f"{scheme} (t2 kept samples)" + (f", strip {best}" if scheme == "honest" else ""))
    ax.axis("off")
handles = [plt.Line2D([], [], color=c, lw=3, label=s) for s, c in colors.items()]
fig.legend(handles=handles, loc="lower center", ncol=3)
png = ROOT / "outputs" / f"{AOI}_splits.png"
fig.savefig(png, dpi=110, bbox_inches="tight")
print(f"\nsaved {out_csv}\nsaved {png}")
