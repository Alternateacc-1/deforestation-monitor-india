"""Score the hand check of the t2 labels.

Confusion matrix, per-class accuracy with Wilson intervals and accuracy weighted by map class shares.
"""

import sys

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import binary_dilation, label, uniform_filter

from defmon.agreement import agreement
from defmon.estimators import stehman, wilson
from defmon.paths import ROOT

AOI = "hasdeo"
SEASON = "t2"
EXCLUDE = [1]  # not blind
LABELS = "_v1" if len(sys.argv) > 1 and sys.argv[1] == "v1" else ""
NAMES = {1: "forest", 0: "non-forest", 255: "ignore"}
Z = 1.96  # 95%

mine = pd.read_csv(ROOT / "reference" / f"{AOI}_{SEASON}_checkpoints_labelled.csv")
key = pd.read_csv(ROOT / "reference" / f"{AOI}_{SEASON}_checkpoints_key.csv")
df = key.merge(mine[["point_id", "my_label"]], on="point_id")
assert len(df) == len(key) == len(mine)
df = df[~df.point_id.isin(EXCLUDE)].copy()
df["map"] = df["label"].map(NAMES)
print(f"points scored: {len(df)} (excluded: {EXCLUDE})")


# context of each point, from layers that are not the DW label itself
lab_map = rasterio.open(ROOT / "data" / f"{AOI}_{SEASON}_labels{LABELS}.tif").read(1)
print(f"map label file: {AOI}_{SEASON}_labels{LABELS}.tif")
wc = rasterio.open(ROOT / "data" / f"{AOI}_worldcover2021.tif").read(1)
loss = rasterio.open(ROOT / "data" / f"{AOI}_hansen_lossyear.tif").read(1)
tree_share = uniform_filter((wc == 10).astype("float32"), size=21)  # WorldCover tree share in a 210 m window
# "near mine" proxy: within 300 m of a big (>= 50 ha) connected patch of WorldCover bare / sparse (60) or Hansen loss.
# Only 2 patches pass (906 ha = pit + dumps, 129 ha). Without the size rule the scattered bare pixels made 48% of the
# grid "near mine", which is meaningless. Still a rough proxy, not a mine map.
disturbed = (wc == 60) | ((loss >= 1) & (loss <= 25))
patches, _ = label(disturbed)
sizes = np.bincount(patches.ravel())
sizes[0] = 0
big = np.isin(patches, np.nonzero(sizes >= 5000)[0])  # 5000 px = 50 ha
near_mine = binary_dilation(big, iterations=30)  # 30 px = 300 m (square neighbourhood)
r, c = df["row"].to_numpy(), df["col"].to_numpy()
df["tree_share_210m"] = tree_share[r, c].round(2)
print(f"'near mine / bare' proxy covers {100 * near_mine.mean():.1f}% of the grid")
df["context"] = np.where(
    near_mine[r, c],
    "near mine / bare",
    np.where(
        tree_share[r, c] >= 0.8,
        "dense forest",
        np.where(tree_share[r, c] >= 0.2, "patchy / mixed", "open (crop, grass)"),
    ),
)

# 1) confusion matrix, forest / non-forest strata (ignore points are reported separately)
s = df[df.label != 255]
print("\nconfusion matrix (rows = map label, columns = labeller):")
print(pd.crosstab(s["map"], s["my_label"], margins=True).to_string())

# 2) per-class label accuracy = share of points of that map class that the labeller confirmed (unsure left out)
print("\nper-class label accuracy (unsure left out), 95% Wilson interval:")
acc = {}
for cls, name in [(1, "forest"), (0, "non-forest")]:
    g = s[(s.label == cls) & (s.my_label != "unsure")]
    k, n = int((g.my_label == name).sum()), len(g)
    lo, hi = wilson(k, n)
    acc[cls] = (k, n)
    unsure = int(((s.label == cls) & (s.my_label == "unsure")).sum())
    print(
        f"  map {name:10s}: {k}/{n} = {100 * k / n:.1f}%  [{100 * lo:.1f}, {100 * hi:.1f}]   "
        f"unsure {unsure} of {unsure + n}"
    )

# 3) overall label accuracy over the pixels the scored label file gives a class (Stehman 2014 ratio estimator).
# Strata = labels at sampling time (v1, incl. ignore) with their pixel counts: the current labels also give a class
# to some v1-ignore pixels, which only ignore-stratum points cover.
strata_map = rasterio.open(ROOT / "data" / f"{AOI}_{SEASON}_labels_v1.tif").read(1)
assert (strata_map[r, c] == df["label"].to_numpy()).all(), "key labels should be the v1 file"
N_h = {h: int((strata_map == h).sum()) for h in [1, 0, 255]}
d = df[df.my_label != "unsure"]
now = lab_map[d["row"], d["col"]]
x = np.isin(now, [0, 1]).astype(float)  # 1 = the scored label file gives this point a class
y = x * (d.my_label.to_numpy() == pd.Series(now).map(NAMES).to_numpy())  # and the labeller agrees with it
oa, se = stehman(y, x, d["label"].to_numpy(), N_h)
print(
    f"\noverall label accuracy on pixels labelled in {AOI}_{SEASON}_labels{LABELS}.tif (Stehman ratio, strata = "
    f"sampling labels incl. ignore): {100 * oa:.1f}% (SE {100 * se:.1f}), 95% +/- {100 * Z * se:.1f}"
)
print(f"  decided points used: {len(d)}, of them in the labelled area: {int(x.sum())}")
print("  note: unsure points are left out, so this is accuracy on the points the labeller could decide")

# 4) unsure counts
print(
    "\nunsure by map class:",
    df.groupby("map")["my_label"].apply(lambda x: f"{(x == 'unsure').sum()} of {len(x)}").to_dict(),
)

# 5) the ignore points
ig = df[df.label == 255]
print("\nignore points (DW 0.2-0.6, or WorldCover disagreed):")
print("  labeller:", ig.my_label.value_counts().to_dict())
print("  by DW trees mean (rows) vs labeller (columns):")
print(pd.crosstab(pd.cut(ig.dw_trees, [0, 0.2, 0.4, 0.6, 1]), ig.my_label).to_string())
print("  WorldCover tree cover among them:", int((ig.worldcover == 10).sum()), "of", len(ig))

# 6) disagreements by context (forest / non-forest strata)
print("\nby context (forest / non-forest strata): decided = forest or non-forest answer")
rows = []
for (ctx, m), g in s.groupby(["context", "map"]):
    dec = g[g.my_label != "unsure"]
    agree = int((dec.my_label == m).sum())
    rows.append(
        {
            "context": ctx,
            "map": m,
            "points": len(g),
            "unsure": len(g) - len(dec),
            "decided": len(dec),
            "agree": agree,
            "disagree": len(dec) - agree,
            "agree_%": round(100 * agree / len(dec), 1) if len(dec) else np.nan,
        }
    )
print(pd.DataFrame(rows).to_string(index=False))
print("\ndisagreeing points:")
dis = s[(s.my_label != "unsure") & (s.my_label != s["map"])]
print(
    dis[["point_id", "map", "my_label", "dw_trees", "worldcover", "tree_share_210m", "context"]].to_string(index=False)
)

# 7) self-agreement: 30 random points labelled a second time, ids hidden (make_labelling_page.py recheck)
re_path = ROOT / "reference" / f"{AOI}_{SEASON}_recheck_labelled.csv"
if re_path.exists():
    re = pd.read_csv(re_path)[["point_id", "my_label"]].rename(columns={"my_label": "second"})
    both = re.merge(mine[["point_id", "my_label"]].rename(columns={"my_label": "first"}), on="point_id")
    both = both.merge(key[["point_id", "label"]], on="point_id")
    both["map"] = both["label"].map(NAMES)
    assert len(both) == len(re) and not both.point_id.isin(EXCLUDE).any()
    print(f"\nself-agreement re-check ({len(both)} points), rows = first answer, columns = second answer:")
    print(pd.crosstab(both["first"], both["second"], margins=True).to_string())
    a = agreement(both["first"], both["second"])
    k, n = a["same"], a["n"]
    lo, hi = wilson(k, n)
    print(f"  same answer (3 classes incl. unsure): {k}/{n} = {100 * k / n:.1f}%  [{100 * lo:.1f}, {100 * hi:.1f}]")
    k2, n2 = a["same_decided"], a["n_decided_both"]
    lo, hi = wilson(k2, n2)
    print(f"  same answer when decided both times: {k2}/{n2} = {100 * k2 / n2:.1f}%  [{100 * lo:.1f}, {100 * hi:.1f}]")
    print(
        f"  unsure in first only: {a['unsure_first_only']}, second only: {a['unsure_second_only']}, "
        f"both: {a['unsure_both']}"
    )
    print(
        "  by map label (same answer / points):",
        {m: f"{int((g['first'] == g['second']).sum())}/{len(g)}" for m, g in both.groupby("map")},
    )
    changed = both[both["first"] != both["second"]]
    print("  changed points:")
    print(changed[["point_id", "map", "first", "second"]].to_string(index=False))

# 8) points whose label differs between the key (sampling time) and the label file used here
df["label_now"] = lab_map[df["row"], df["col"]]
moved = df[df.label != df.label_now]
assert (moved.label == 255).all(), "only ignore points should change label"
print(
    f"\npoints whose label changed since sampling ({len(moved)} of {len(df)} scored; "
    "strata above stay the sampling labels):"
)
if len(moved):
    moved = moved.assign(now=moved.label_now.map(NAMES))
    print(moved[["point_id", "map", "now", "my_label", "dw_trees", "worldcover", "context"]].to_string(index=False))
