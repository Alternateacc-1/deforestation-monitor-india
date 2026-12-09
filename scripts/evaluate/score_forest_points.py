"""Score forest maps on their reference points.

Stehman overall accuracy on decided points and paired differences with Holm-adjusted p. Strip / CV U-Nets, the
label map and the leakage check are secondary.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import binomtest, norm

from defmon.estimators import stehman, wilson
from defmon.paths import ROOT

AOI = sys.argv[1]
ANSWERS = Path(sys.argv[2])
SEASON = "t2"
Z = 1.96
SEEDS = [0, 1, 2]
SCHEMES = ["honest", "leaky_tiles", "leaky_overlap"]
PRIMARY = ["unet_deployed", "lgbm_all", "ndvi_all"]
PAIRS = [("unet_deployed", "lgbm_all"), ("unet_deployed", "ndvi_all"), ("lgbm_all", "ndvi_all")]
NAMES = {1: "forest", 0: "non-forest"}

MAPS = ROOT / "outputs" / AOI


def kn(agree):
    # "k/n = x% [lo, hi]" for a boolean array
    agree = np.asarray(agree)
    k, n = int(agree.sum()), len(agree)
    if n == 0:
        return "0/0"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def read_map(name):
    with rasterio.open(MAPS / f"{AOI}_{SEASON}_{name}.tif") as src:
        return src.read(1)


def to_class(v):
    # map value -> 1 forest / 0 non-forest: forest = value > 0.5; NaN (NDVI without a valid pixel) = non-forest
    return (np.nan_to_num(np.asarray(v, "float64"), nan=0.0) > 0.5).astype(int)


def accuracy(pred, r, h, N_h):
    # overall, user's and producer's accuracy per class (estimate, SE)
    out = {"overall": stehman((pred == r).astype(float), None, h, N_h)}
    for cls in [1, 0]:
        both = ((pred == cls) & (r == cls)).astype(float)
        out[f"UA {NAMES[cls]}"] = stehman(both, (pred == cls).astype(float), h, N_h)
        out[f"PA {NAMES[cls]}"] = stehman(both, (r == cls).astype(float), h, N_h)
    return out


def pct(a):
    return f"{100 * a[0]:.1f} ({100 * a[1]:.1f})"


# ---- points, answers, strata
key = pd.read_csv(ROOT / "reference" / f"{AOI}_{SEASON}_refpoints_key.csv")
ans = pd.read_csv(ANSWERS, dtype={"my_label": str}, keep_default_na=False)
df = key.merge(ans[["point_id", "my_label"]], on="point_id")
assert len(df) == len(key) == len(ans) == 100
assert set(df.my_label) <= {"forest", "non-forest", "unsure"}, "every point needs an answer"
strata = json.loads((ROOT / "reference" / f"{AOI}_{SEASON}_refpoints_strata.json").read_text())
N_h = {int(h): n for h, n in strata["N_h"].items()}
R, C = df.row.to_numpy(), df["col"].to_numpy()

maps = {}  # name -> 1 / 0 at each point
stratifier = read_map("unet_deployed")
assert stratifier.size == sum(N_h.values()), "strata json does not fit the map grid"
assert (to_class(stratifier[R, C]) == df.stratum).all(), "key stratum differs from the deployed U-Net map"
names = (
    PRIMARY
    + [f"{s}_seed{k}" for s in SCHEMES for k in SEEDS]
    + [f"{s}_mean" for s in SCHEMES]
    + [f"cv{k}" for k in range(4)]
    + ["cv_mean"]
)
for m in names:
    maps[m] = to_class(read_map(m)[R, C])
ref = df.my_label.map({"forest": 1, "non-forest": 0, "unsure": -1}).to_numpy()
dec = ref >= 0
h = df.stratum.to_numpy()
n_dec = int(dec.sum())
print(
    f"{AOI} reference points: {len(df)}, decided {n_dec}, unsure by stratum (deployed U-Net map class):",
    {NAMES[s]: f"{int(((h == s) & ~dec).sum())} of {int((h == s).sum())}" for s in [1, 0]},
)
print("stratum pixel shares (deployed U-Net t2):", {NAMES[s]: round(n / sum(N_h.values()), 4) for s, n in N_h.items()})
print("estimand: overall accuracy on DECIDED points, unsure assumed missing at random within a stratum")

# ---- 1) primary
print("\n1) PRIMARY. Stehman overall accuracy, % (SE), decided points")
for m in PRIMARY:
    print(f"   {m:14s} {pct(stehman((maps[m][dec] == ref[dec]).astype(float), None, h[dec], N_h))}")
print("   paired differences D = OA(A) - OA(B) (Stehman, d = 1[A right] - 1[B right]); test = D / SE(D), two-sided,")
print("   Holm over the 3 pairs at family-wise alpha 0.05 (k-th smallest p vs 0.05 / (4 - k), stop at the first fail)")
rows = []
for a, b in PAIRS:
    d = (maps[a][dec] == ref[dec]).astype(float) - (maps[b][dec] == ref[dec]).astype(float)
    D, se = stehman(d, None, h[dec], N_h)
    z = D / se if se > 0 else np.nan
    p = 2 * norm.sf(abs(z)) if se > 0 else 1.0
    rows.append(
        {
            "pair": f"{a} - {b}",
            "D %": round(100 * D, 1),
            "SE %": round(100 * se, 1),
            "z": round(z, 2) if se > 0 else "-",
            "p": p,
        }
    )
order = np.argsort([r["p"] for r in rows])
running, stopped = 0.0, False
for k, i in enumerate(order):  # Holm step-down
    running = max(running, min(1.0, (len(rows) - k) * rows[i]["p"]))
    rows[i]["p Holm"] = round(running, 4)
    stopped = stopped or rows[i]["p"] > 0.05 / (len(rows) - k)
    rows[i]["significant (Holm)"] = "yes" if not stopped else "no"
    rows[i]["p"] = round(rows[i]["p"], 4)
print(pd.DataFrame(rows).to_string(index=False))
print("   exact McNemar on the sample (unweighted, DESCRIPTIVE ONLY): b = A right / B wrong, c = A wrong / B right")
for a, b in PAIRS:
    ra, rb = maps[a][dec] == ref[dec], maps[b][dec] == ref[dec]
    nb, nc = int((ra & ~rb).sum()), int((~ra & rb).sum())
    p = binomtest(min(nb, nc), nb + nc, 0.5).pvalue if nb + nc else 1.0
    print(f"   {a} vs {b}: b = {nb}, c = {nc}, exact two-sided p = {p:.4f}")

# ---- 2) secondary: UA / PA, bounds, reference share
COLS = ["overall", "UA forest", "PA forest", "UA non-forest", "PA non-forest"]
print("\n2) secondary: Stehman UA / PA per class, % (SE), decided points; then unsure bounds of the overall accuracy")
est, bounds = [], []
for m in PRIMARY:
    a = accuracy(maps[m][dec], ref[dec], h[dec], N_h)
    est.append({"map": m, **{c: pct(a[c]) for c in COLS}})
    hi = stehman((np.where(dec, ref, maps[m]) == maps[m]).astype(float), None, h, N_h)[0]  # unsure = agree
    lo = stehman((np.where(dec, ref, 1 - maps[m]) == maps[m]).astype(float), None, h, N_h)[0]  # unsure = disagree
    bounds.append(
        f"   {m:14s} overall accuracy over all 100 points with unsure as all-disagree / all-agree: "
        f"[{100 * lo:.1f}, {100 * hi:.1f}]"
    )
print(pd.DataFrame(est).to_string(index=False))
print("\n".join(bounds))
e = stehman((ref[dec] == 1).astype(float), None, h[dec], N_h)
print(f"   reference forest share of the grid (decided-point estimate): {pct(e)}")

# ---- 3) secondary models and DW labels
print("\n3) secondary models: Stehman overall accuracy, % (SE), decided points")
for m in names[len(PRIMARY) :]:
    print(f"   {m:20s} {pct(stehman((maps[m][dec] == ref[dec]).astype(float), None, h[dec], N_h))}")
with rasterio.open(ROOT / "data" / f"{AOI}_{SEASON}_labels.tif") as src:
    dw = src.read(1)
dw_pt = dw[R, C].astype(int)
has = dec & (dw_pt != 255)
print(
    f"   DW v2 label map, decided points where it has a class ({int(has.sum())} of {n_dec}; not a probability "
    f"sample of the grid, unweighted): agreement {kn(dw_pt[has] == ref[has])}"
)
lab = dw != 255
print(
    f"   agreement of the primary maps with the DW v2 labels on all labelled pixels ({100 * lab.mean():.1f}% of "
    "the grid; 'agreement with DW', DW is a model too):"
)
for m in PRIMARY:
    print(f"   {m:14s} {100 * np.mean(to_class(read_map(m)[lab]) == dw[lab]):.1f}%")

# ---- 4) leakage section
print("\n4) leakage section: 'difference in Singrauli accuracy between split schemes' (not a pure leakage measure)")
print(
    f"   pixel disagreement honest vs leaky (t2, whole grid); cutoff 3.84 / n_decided = {100 * 3.84 / n_dec:.2f}%"
    " (guide only, not a guarantee: below it, a sample that hits disagreement pixels at the box rate holds fewer"
    " than 3.84 discordant decided points; the 50 / 50 stratified sample can hit more or fewer. Observed counts"
    " per seed are printed below the scheme differences):"
)
for kind in ["seed0", "mean"]:
    hon = read_map(f"honest_{kind}") > 0.5
    for s in SCHEMES[1:]:
        dis = np.mean(hon != (read_map(f"{s}_{kind}") > 0.5))
        print(
            f"   {kind:5s} honest vs {s:13s} {100 * dis:.2f}%  -> "
            + ("below the cutoff (expected < 3.84 discordant points)" if dis < 3.84 / n_dec else "above the cutoff")
        )
print("   optimism = Hasdeo self-estimate (strip test overall accuracy, t2, labelled test pixels, mean of seeds 0-2,")
print(
    "   treated as fixed) - Singrauli estimate (mean over seeds of each seed map's Stehman OA); SE = Singrauli SE only"
)
right = {}
for s in SCHEMES:
    self_est = np.mean(
        [
            next(
                r["overall_acc"]
                for r in json.loads((ROOT / "outputs" / "metrics" / f"unet_{s}_seed{k}_v2.json").read_text())["test"]
                if r["season"] == SEASON and r["subset"] == "all"
            )
            for k in SEEDS
        ]
    )
    right[s] = np.mean([(maps[f"{s}_seed{k}"][dec] == ref[dec]).astype(float) for k in SEEDS], axis=0)
    sing, se = stehman(right[s], None, h[dec], N_h)
    print(
        f"   {s:13s} Hasdeo {100 * self_est:.2f}%  Singrauli {100 * sing:.1f}% (SE {100 * se:.1f})  "
        f"optimism {100 * (self_est - sing):.1f} pp (SE {100 * se:.1f})"
    )
print("   difference between schemes (Stehman, d = mean over seeds of 1[A right] - 1[B right]):")
for s in SCHEMES[1:]:
    D, se = stehman(right["honest"] - right[s], None, h[dec], N_h)
    z = D / se if se > 0 else np.nan
    print(
        f"   honest - {s:13s} D = {100 * D:.1f} pp (SE {100 * se:.1f})"
        + (f", z = {z:.2f}" if se > 0 else ", SE 0 (no discordant points)")
    )
print(
    "   observed discordant decided points per seed map, "
    "b = honest right / leaky wrong, c = honest wrong / leaky right:"
)
for s in SCHEMES[1:]:
    bc = []
    for k in SEEDS:
        hon_ok = maps[f"honest_seed{k}"][dec] == ref[dec]
        s_ok = maps[f"{s}_seed{k}"][dec] == ref[dec]
        bc.append(f"seed {k}: {int((hon_ok & ~s_ok).sum())} / {int((~hon_ok & s_ok).sum())}")
    print(f"   honest vs {s:13s} " + ", ".join(bc))

# ---- per-point table
for m in names:
    df[f"{m}_class"] = maps[m]
df["dw_v2_label"] = dw_pt
out = ROOT / "outputs" / f"{AOI}_{SEASON}_refpoints_scored.csv"
df.to_csv(out, index=False)
print(f"\nsaved {out.relative_to(ROOT)}")
