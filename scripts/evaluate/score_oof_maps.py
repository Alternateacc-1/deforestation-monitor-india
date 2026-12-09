"""Score the out-of-fold maps and the label maps (t2) on the hand-check points.

Per-stratum agreement, Stehman accuracies, exact McNemar tests and agreement per CV fold.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import segmentation_models_pytorch as smp
import torch
from rasterio.transform import rowcol
from scipy.stats import binomtest

from defmon import metrics as M
from defmon.estimators import stehman, wilson
from defmon.paths import ROOT

ANSWERS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reference" / "hasdeo_t2_checkpoints_labelled.csv"
RC_ANSWERS = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "reference" / "hasdeo_large_t2_rulecheck_labelled.csv"
TAG = sys.argv[3] if len(sys.argv) > 3 else ""
EXCLUDE = [1]  # not blind
Z = 1.96
STRIP_SEEDS = [0, 1, 2]
BAND_ORDER = [2, 1, 0, 3, 4, 5]  # same as train_unet.py: file is blue, green, red, nir, swir16, swir22
NAMES = {1: "forest", 0: "non-forest", 255: "ignore"}
OOF_MAPS = ["unet_oof", "lgbm_oof", "ndvi_oof"]
LABEL_MAPS = ["labels_v1", "labels_v2"]


def kn(agree):
    # "k/n = x% [lo, hi]" for a boolean array
    agree = np.asarray(agree)
    k, n = int(agree.sum()), len(agree)
    if n == 0:
        return "0/0"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def read_at(path, R, C):
    with rasterio.open(path) as src:
        return src.read(1)[R, C]


def to_class(values, kind):
    # map value -> 1 forest / 0 non-forest. prob: forest = p > 0.5; pred: 1 / 0, NaN (no data) = non-forest
    v = np.asarray(values, "float64")
    if kind == "prob":
        assert not np.isnan(v).any(), "probability map has no value at a point"
        return (v > 0.5).astype(int)
    return (v == 1).astype(int)  # NaN == 1 is False -> non-forest


# ---- hand-check points and answers
key = pd.read_csv(ROOT / "reference" / "hasdeo_t2_checkpoints_key.csv")
ans = pd.read_csv(ANSWERS)
df = key.merge(ans[["point_id", "my_label"]], on="point_id")
assert len(df) == len(key) == len(ans)
df = df[~df.point_id.isin(EXCLUDE)].reset_index(drop=True)
df["stratum"] = df["label"].map(NAMES)
assert set(df.my_label) <= {"forest", "non-forest", "unsure"}

# small (10 km) grid -> large grid: same 10 m pixels, so a fixed offset; check it with each point's x / y
with (
    rasterio.open(ROOT / "data" / "hasdeo_t2_labels_v1.tif") as small,
    rasterio.open(ROOT / "data" / f"{M.AOI}_t2_labels.tif") as big,
):
    assert small.crs == big.crs and small.res == big.res == (10.0, 10.0)
    row_off = round((big.transform.f - small.transform.f) / 10)  # top edges, rows grow downwards
    col_off = round((small.transform.c - big.transform.c) / 10)
    assert all(small.index(x, y) == (r, c) for x, y, r, c in zip(df.x, df.y, df.row, df["col"]))
    assert all(big.index(x, y) == (r + row_off, c + col_off) for x, y, r, c in zip(df.x, df.y, df.row, df["col"]))
    v1_small = small.read(1)
    big_shape, big_tf = big.shape, big.transform
df["R"], df["C"] = df.row + row_off, df["col"] + col_off
print(f"hand-check points: {len(df)}, small -> large grid offset rows +{row_off}, cols +{col_off}")
print(
    f"population = the 10 km box: {v1_small.size:,} px = {100 * v1_small.size / (big_shape[0] * big_shape[1]):.1f}% "
    f"of {M.AOI}"
)

# sampling strata = v1 t2 labels of the small grid; check the key agrees, then the pixel counts N_h
assert (v1_small[df.row, df["col"]] == df.label).all(), "key label differs from the v1 label file"
N3 = {h: int((v1_small == h).sum()) for h in [1, 0, 255]}
assert sum(N3.values()) == v1_small.size
N2 = {h: N3[h] for h in [1, 0]}  # forest / non-forest strata only
print("stratum pixel shares (v1 t2, 10 km grid):", {NAMES[h]: round(n / v1_small.size, 4) for h, n in N3.items()})

# ---- maps at each point: 1 = forest, 0 = non-forest (label maps: 255 = ignore, no class)
oof = ROOT / "outputs" / "oof"
df["unet_prob"] = read_at(oof / "unet_cv_t2_prob.tif", df.R, df.C)
df["lgbm_prob"] = read_at(oof / "lgbm_cv_t2_prob.tif", df.R, df.C)
df["ndvi_pred"] = read_at(oof / "ndvi_cv_t2_pred.tif", df.R, df.C)
print(f"NDVI OOF has no data (scored as non-forest) at {int(np.isnan(df.ndvi_pred).sum())} points")
maps = {
    "unet_oof": to_class(df.unet_prob, "prob"),
    "lgbm_oof": to_class(df.lgbm_prob, "prob"),
    "ndvi_oof": to_class(df.ndvi_pred, "pred"),
}
maps["labels_v1"] = df.label.to_numpy()  # the sampling map itself
maps["labels_v2"] = read_at(ROOT / "data" / f"{M.AOI}_t2_labels.tif", df.R, df.C).astype(int)  # training labels
v1_big = read_at(ROOT / "data" / f"{M.AOI}_t2_labels_v1.tif", df.R, df.C)
print(
    f"v1 label, small vs large grid file, differs at {int((v1_big != df.label).sum())} points; "
    f"v1 vs v2 (large) differs at {int((maps['labels_v2'] != df.label).sum())} points"
)

# CV fold of each point (the quadrant it is test in) and its honest strip role
tiles = pd.read_csv(ROOT / "data" / f"{M.AOI}_cv_tiles.csv")
fold_of = tiles[tiles.role == "test"].set_index(["tile_row", "tile_col"])["fold"]
df["fold"] = [int(fold_of[(r // M.TILE, c // M.TILE)]) for r, c in zip(df.R, df.C)]
hm = M.split_masks("honest", big_shape)["t2"]
df["honest_role"] = np.select(
    [hm["train"][df.R, df.C], hm["val"][df.R, df.C], hm["test"][df.R, df.C]], ["train", "val", "test"], "gap"
)

# ---- strip U-Net (honest, best val checkpoint) at each point: a 256 px window centred on the point
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"strip U-Net inference on {dev}")
labels = M.load_labels()
masks = M.split_masks("honest", labels["t1"].shape)
images = {}
for s in M.SEASONS:
    with rasterio.open(ROOT / "data" / f"{M.AOI}_{s}_composite.tif") as src:
        assert list(src.descriptions) == ["blue", "green", "red", "nir", "swir16", "swir22"]
        images[s] = src.read()[BAND_ORDER]
train_px = np.concatenate([images[s][:, masks[s]["train"]] for s in M.SEASONS], axis=1)  # as in train_unet.py
mean, std = np.nanmean(train_px, axis=1), np.nanstd(train_px, axis=1)
del train_px
x2 = np.nan_to_num((images["t2"] - mean[:, None, None]) / std[:, None, None], nan=0.0).astype("float32")
del images
H, W = x2.shape[1:]
r0 = np.clip(df.R.to_numpy() - M.TILE // 2, 0, H - M.TILE)
c0 = np.clip(df.C.to_numpy() - M.TILE // 2, 0, W - M.TILE)
for seed in STRIP_SEEDS:
    name = f"unet_honest_seed{seed}_v2"
    cfg = json.loads((ROOT / "outputs" / "metrics" / f"{name}.json").read_text())["config"]
    assert np.allclose(cfg["band_mean"], mean, atol=1e-5) and np.allclose(cfg["band_std"], std, atol=1e-5)
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=6, classes=1).to(dev)
    model.load_state_dict(torch.load(ROOT / "outputs" / "models" / f"{name}.pt", map_location=dev, weights_only=True))
    model.eval()
    p = []
    with torch.no_grad():
        for i in range(0, len(df), 16):
            x = torch.from_numpy(
                np.stack([x2[:, a : a + M.TILE, b : b + M.TILE] for a, b in zip(r0[i : i + 16], c0[i : i + 16])])
            )
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):  # fp32 on CPU
                p.append(torch.sigmoid(model(x.to(dev)).float())[:, 0].cpu().numpy())
    p = np.concatenate(p)
    df[f"strip_s{seed}_prob"] = p[np.arange(len(df)), df.R.to_numpy() - r0, df.C.to_numpy() - c0]
    maps[f"strip_s{seed}"] = to_class(df[f"strip_s{seed}_prob"], "prob")
STRIP = [f"strip_s{seed}" for seed in STRIP_SEEDS]

# ---- scoring
ref = df.my_label.map({"forest": 1, "non-forest": 0, "unsure": -1}).to_numpy()
dec = ref >= 0
strat = df.label.to_numpy()
for m, pred in maps.items():
    df[f"{m}_class"] = pred
print(
    f"\nestimand: agreement on DECIDED points. decided {int(dec.sum())} of {len(df)}; unsure by stratum:",
    {NAMES[h]: f"{int(((strat == h) & ~dec).sum())} of {int((strat == h).sum())}" for h in [1, 0, 255]},
)

print("\n1) agreement with the labeller per stratum (decided points); label maps have no class in the ignore stratum")
rows = []
for m, pred in maps.items():
    r = {"map": m}
    for h in [1, 0, 255]:
        sel = dec & (strat == h)
        r[NAMES[h]] = "-" if m in LABEL_MAPS and h == 255 else kn(pred[sel] == ref[sel])
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))


def accuracy(pred, r, h, N_h):
    # overall, user's and producer's accuracy per class (estimate, SE) for points with a reference class
    out = {"overall": stehman((pred == r).astype(float), None, h, N_h)}
    for cls in [1, 0]:
        both = ((pred == cls) & (r == cls)).astype(float)
        out[f"UA {NAMES[cls]}"] = stehman(both, (pred == cls).astype(float), h, N_h)
        out[f"PA {NAMES[cls]}"] = stehman(both, (r == cls).astype(float), h, N_h)
    return out


COLS = ["overall", "UA forest", "PA forest", "UA non-forest", "PA non-forest"]


def stehman_table(map_names, N_h):
    # estimate (SE) on decided points, then the bounds with unsure = all-agree / all-disagree (all points)
    sel = dec & np.isin(strat, list(N_h))
    allp = np.isin(strat, list(N_h))
    est, bounds = [], []
    for m in map_names:
        pred = maps[m]
        assert (pred[allp] != 255).all(), f"{m} has no class at a scored point"
        a = accuracy(pred[sel], ref[sel], strat[sel], N_h)
        est.append({"map": m, **{c: f"{100 * a[c][0]:.1f} ({100 * a[c][1]:.1f})" for c in COLS}})
        hi_ref = np.where(dec, ref, pred)[allp]  # unsure -> the map's class (agree)
        lo_ref = np.where(dec, ref, 1 - pred)[allp]  # unsure -> the other class (disagree)
        hi = accuracy(pred[allp], hi_ref, strat[allp], N_h)
        lo = accuracy(pred[allp], lo_ref, strat[allp], N_h)
        bounds.append({"map": m, **{c: f"[{100 * lo[c][0]:.1f}, {100 * hi[c][0]:.1f}]" for c in COLS}})
    return pd.DataFrame(est), pd.DataFrame(bounds), est


print("\n2) Stehman (2014), strata = v1 t2 labels (10 km grid) with their pixel shares. estimate (SE), %")
print("   on decided points (unsure assumed like decided points of the same stratum)")
results = {}
for title, names, N_h in [
    ("2a) model maps, all 3 strata (forest, non-forest, ignore) = the whole 10 km box", OOF_MAPS + STRIP, N3),
    (
        "2b) model maps and label maps, forest + non-forest strata only (the labelled area, "
        f"{100 * sum(N2.values()) / v1_small.size:.1f}% of the box)",
        OOF_MAPS + LABEL_MAPS + STRIP,
        N2,
    ),
]:
    est, bounds, raw = stehman_table(names, N_h)
    results[title[:3]] = raw
    print(f"\n{title}")
    print(est.to_string(index=False))
    print("   bounds = the estimate over ALL points with unsure counted as all-disagree / all-agree. They always")
    print("   contain the decided-point overall accuracy, but not necessarily the decided-point UA / PA:")
    print(bounds.to_string(index=False))
    if title.startswith("2b"):
        # v2 only adds non-forest pixels inside the v1 ignore area, so on these two strata v2 = v1 at every point
        print(
            "   note: labels_v2 equals labels_v1 on these strata by construction (v2 only adds pixels in the v1 ignore"
        )
        print("   area), so its row says nothing about v2 label quality")
e, se = stehman((ref[dec] == 1).astype(float), None, strat[dec], N3)
print(f"\n   reference forest share of the 10 km box (decided-point estimate): {100 * e:.1f}% (SE {100 * se:.1f})")

print(
    "\n   strip U-Net (honest, best val checkpoint) = IN-SAMPLE REFERENCE (points in its train / gap:",
    df.honest_role.value_counts().to_dict(),
    ")",
)
print("   mean +- std over seeds 0-2 = SEED SPREAD ONLY, no sampling error:")
for key_, raw in results.items():
    for col in COLS:
        vals = [float(r[col].split()[0]) for r in raw if r["map"] in STRIP]
        print(
            f"   {key_} {col:14s} {np.mean(vals):.1f} +- {np.std(vals, ddof=1):.1f} "
            f"(seeds {', '.join(f'{v:.1f}' for v in vals)})"
        )

print("\n3) exact McNemar between OOF maps (decided points, all strata, unweighted - a test on these points,")
print("   not on the area estimate). b = first right / second wrong, c = first wrong / second right")
for a, b in [("unet_oof", "lgbm_oof"), ("unet_oof", "ndvi_oof"), ("lgbm_oof", "ndvi_oof")]:
    ra, rb = maps[a][dec] == ref[dec], maps[b][dec] == ref[dec]
    nb, nc = int((ra & ~rb).sum()), int((~ra & rb).sum())
    p = binomtest(min(nb, nc), nb + nc, 0.5).pvalue if nb + nc else 1.0
    print(f"   {a} vs {b}: b = {nb}, c = {nc}, exact two-sided p = {p:.4f}")

print("\n4) agreement per CV fold (decided points; descriptive only, no rule), overall and per stratum")
fold = df.fold.to_numpy()
for m in OOF_MAPS + STRIP:
    print(f"  {m}:")
    for k in range(4):
        this, other = dec & (fold == k), dec & (fold != k)
        per = "  ".join(
            f"{NAMES[h]} {kn(maps[m][this & (strat == h)] == ref[this & (strat == h)])}" for h in [1, 0, 255]
        )
        print(
            f"    fold {k}: all {kn(maps[m][this] == ref[this])} | {per} || "
            f"other folds {kn(maps[m][other] == ref[other])}"
        )

# ---- rule check, by group (context only)
rk = pd.read_csv(ROOT / "reference" / f"{M.AOI}_t2_rulecheck_key.csv")
ra_ = pd.read_csv(RC_ANSWERS)
rc = rk.merge(ra_[["point_id", "my_label"]], on="point_id")
assert len(rc) == len(rk) == len(ra_) == 60
assert all(tuple(rowcol(big_tf, x, y)) == (r, c) for x, y, r, c in zip(rc.x, rc.y, rc.row, rc["col"]))
rref = rc.my_label.map({"forest": 1, "non-forest": 0, "unsure": -1}).to_numpy()
rmaps = {
    "unet_oof": to_class(read_at(oof / "unet_cv_t2_prob.tif", rc.row, rc["col"]), "prob"),
    "lgbm_oof": to_class(read_at(oof / "lgbm_cv_t2_prob.tif", rc.row, rc["col"]), "prob"),
    "ndvi_oof": to_class(read_at(oof / "ndvi_cv_t2_pred.tif", rc.row, rc["col"]), "pred"),
    "labels_v1": read_at(ROOT / "data" / f"{M.AOI}_t2_labels_v1.tif", rc.row, rc["col"]).astype(int),
    "labels_v2": read_at(ROOT / "data" / f"{M.AOI}_t2_labels.tif", rc.row, rc["col"]).astype(int),
}
assert (rmaps["labels_v1"] == rc.label_old).all(), "rule-check key label_old differs from the v1 label file"
print(
    "\n5) rule-check points by group (context only, not a probability sample; these answers chose the v2 rule);"
    " decided points;\n   label maps only where they have a class ('-' = no class at any of them):"
)
rows = []
for g in ["added", "old_forest", "old_nonforest"]:
    sel = (rc.group == g).to_numpy() & (rref >= 0)
    r = {"group": g, "decided": int(sel.sum()), "unsure": int(((rc.group == g).to_numpy() & (rref < 0)).sum())}
    for m, pred in rmaps.items():
        if m in LABEL_MAPS:  # label maps: score only where they have a class, report how many points that is
            has = sel & (pred != 255)
            r[m] = (
                "-" if not has.any() else f"{kn(pred[has] == rref[has])} (class at {int(has.sum())}/{int(sel.sum())})"
            )
        else:
            r[m] = kn(pred[sel] == rref[sel])
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))

# ---- per-point table and U-Net disagreements
out = ROOT / "outputs" / f"oof_points_t2{TAG}.csv"
df.to_csv(out, index=False)
print(f"\nsaved {out.relative_to(ROOT)}")
dis = df[dec & (maps["unet_oof"] != ref)]
print(f"\n6) U-Net OOF vs labeller disagreements ({len(dis)}):")
print(
    dis[["point_id", "stratum", "my_label", "fold", "honest_role", "unet_prob", "dw_trees", "worldcover"]]
    .round(3)
    .to_string(index=False)
)
