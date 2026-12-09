"""Score the change map on its reference points.

Loss area (Olofsson / Stehman) and user's accuracy of change, with bounds for undecided points. Producer's accuracy
and the LightGBM / NDVI change maps are secondary.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from defmon.estimators import loss_area_ha, stehman, wilson
from defmon.paths import ROOT

AOI = "hasdeo_large"
ANSWERS = Path(sys.argv[1])
Z = 1.96
PX_HA = 0.01  # one 10 m pixel = 100 m2 = 0.01 ha
STRATA = {1: "change", 2: "stable forest", 3: "possible loss", 4: "other"}
MAPS = {"unet": "U-Net (primary)", "lgbm": "LightGBM", "ndvi": "NDVI"}


def pct(est, se):
    # "x% (SE s), 95% CI [lo, hi]" or "not estimable" when the estimator has no value
    if np.isnan(est):
        return "not estimable"
    return f"{100 * est:.1f}% (SE {100 * se:.1f}), 95% CI [{100 * (est - Z * se):.1f}, {100 * (est + Z * se):.1f}]"


def ha(est, se):
    return f"{est:.1f} ha (SE {se:.1f}), 95% CI [{est - Z * se:.1f}, {est + Z * se:.1f}]"


def reference(t1, t2, small):
    # 1 = loss, 0 = not loss, NaN = undecided
    if t1 == "non-forest" or t2 == "forest":
        return 0.0
    if t1 == "forest" and t2 == "non-forest":
        return 0.0 if small else 1.0
    return np.nan  # (forest, unsure), (unsure, non-forest), (unsure, unsure)


# --- points: key (stratum, row, col) + answers, checked against each other ---
key = pd.read_csv(ROOT / "reference" / f"{AOI}_change_refpoints_key.csv")
ans = pd.read_csv(ANSWERS, dtype={"small_clearing": str}, keep_default_na=False)
assert len(ans) == len(key) and set(ans.point_id) == set(key.point_id), "answers and key have different points"
df = key.merge(ans, on="point_id", suffixes=("", "_ans"))
assert np.allclose(df.lat, df.lat_ans, atol=1e-6) and np.allclose(df.lon, df.lon_ans, atol=1e-6), "lat / lon differ"
ok = {"forest", "non-forest", "unsure"}
assert set(df.my_label_t1) <= ok and set(df.my_label_t2) <= ok, "answer outside forest / non-forest / unsure"
assert set(df.small_clearing) <= {"", "1"}, "small_clearing should be blank or 1"
df["small"] = df.small_clearing == "1"
df["ref"] = [reference(a, b, s) for a, b, s in zip(df.my_label_t1, df.my_label_t2, df.small)]

meta = json.load(open(ROOT / "reference" / f"{AOI}_change_refpoints_strata.json"))
counts = json.load(open(ROOT / "data" / f"{AOI}_change_counts.json"))
N_h = {int(s): n for s, n in meta["N_h"].items()}
assert set(df.stratum) <= set(N_h), "a point has a stratum without a pixel count"

# map values at the points; the strata raster must agree with the key
r, c = df.row.to_numpy(), df.col.to_numpy()
with rasterio.open(ROOT / "outputs" / "change" / f"{AOI}_strata.tif") as src:
    assert (src.read(1)[r, c] == df.stratum.to_numpy()).all(), "strata raster and key disagree"
for m in MAPS:
    with rasterio.open(ROOT / "outputs" / "change" / f"{AOI}_{m}_change.tif") as src:
        df[m] = src.read(1)[r, c].astype(float)
assert ((df.unet == 1) == (df.stratum == 1)).all(), "U-Net change map should equal stratum 1"

h_all = df.stratum.to_numpy()
dec = df.ref.notna().to_numpy()
y, h = df.ref.to_numpy()[dec], h_all[dec]
y_hi = df.ref.fillna(1.0).to_numpy()  # bounds: undecided counted as all loss ...
y_lo = df.ref.fillna(0.0).to_numpy()  # ... and as all not loss
total_ha = PX_HA * sum(N_h.values())

# --- answers per stratum ---
print(f"{AOI} change reference points: {len(df)}, decided {dec.sum()}, answers file {ANSWERS.name}")
print(
    f"sampling: seed {meta['seed']}, min distance {meta['min_dist_m']} m, "
    f"fallbacks fired: {meta['fallbacks'] or 'none'}"
)
print("\nper stratum: pixels (ha), points, decided, loss among decided, undecided, small-clearing ticks")
n_dec = {}
for s, Ns in N_h.items():
    d = df[df.stratum == s]
    n_dec[s] = int(d.ref.notna().sum())
    print(
        f"  {s} {STRATA[s]:<14} {Ns:>9,} px ({Ns * PX_HA:>8,.1f} ha)  n {len(d):>2}  decided {n_dec[s]:>2}  "
        f"loss {int((d.ref == 1).sum()):>2}  undecided {int(d.ref.isna().sum()):>2}  ticks {int(d.small.sum())}"
    )
print("answer pairs (t1, t2) per stratum:")
pairs = pd.crosstab(df.stratum, df.my_label_t1 + " / " + df.my_label_t2)
print("  " + pairs.to_string().replace("\n", "\n  "))

too_few = [s for s in N_h if n_dec[s] < 2]
if too_few:
    print(
        f"\nEMPTY-STRATUM RULE fires: stratum {', '.join(f'{s} {STRATA[s]}' for s in too_few)} has < 2 decided "
        "points (rule set before scoring)"
    )

# --- 1) PRIMARY ---
print("\n1) PRIMARY")
print(f"a) forest-loss area, whole grid {total_ha:,.1f} ha; mapped U-Net change {counts['unet']['px'] * PX_HA:.1f} ha")
if not too_few:
    print(f"   estimate (decided points): {ha(*loss_area_ha(y, h, N_h, PX_HA))}")
else:
    print("   estimate: not estimable (a stratum has < 2 decided points; bounds below)")
    keep = {s: Ns for s, Ns in N_h.items() if s not in too_few}
    sub = np.isin(h, list(keep))
    left_out = sum(N_h[s] for s in too_few) * PX_HA
    print(
        f"   loss area within the other strata {sorted(keep)} only (excludes {left_out:,.1f} ha of stratum "
        f"{too_few}; NOT the total loss area): {ha(*loss_area_ha(y[sub], h[sub], keep, PX_HA))}"
    )
print(f"   bound, undecided = all loss:     {ha(*loss_area_ha(y_hi, h_all, N_h, PX_HA))}")
print(f"   bound, undecided = all not loss: {ha(*loss_area_ha(y_lo, h_all, N_h, PX_HA))}")

print("b) user's accuracy of change (U-Net), change-stratum points only")
in1 = h_all == 1
y1 = df.ref.to_numpy()[in1]
k1, n1, u1 = int(np.nansum(y1)), int((~np.isnan(y1)).sum()), int(np.isnan(y1).sum())
if n1 >= 2:
    print(f"   estimate: {k1}/{n1} decided -> {pct(*stehman(y1[~np.isnan(y1)], None, np.ones(n1), {1: N_h[1]}))}")
elif n1 == 1:
    lo, hi = wilson(k1, 1)
    print(f"   estimate: {k1}/1 decided point, 95% Wilson [{100 * lo:.1f}, {100 * hi:.1f}] (pre-set rule)")
else:
    print("   estimate: not estimable (0 decided points), bounds 0-100% (pre-set rule)")
if n1 + u1 > 0:
    print(
        f"   bounds ({u1} undecided): all loss {100 * (k1 + u1) / (n1 + u1):.1f}%, all not loss "
        f"{100 * k1 / (n1 + u1):.1f}%"
    )

# --- 2) secondary ---
print("\n2) SECONDARY")
print("a) producer's accuracy of change (U-Net)")
if (y == 1).sum() == 0:
    print("   not estimable: no decided point is loss (0/0, pre-set rule)")
elif too_few:
    print("   not estimable: a stratum has < 2 decided points (empty-stratum rule); bounds below")
else:
    print(f"   estimate: {pct(*stehman(y * (df.unet.to_numpy()[dec] == 1), y, h, N_h))}")
u = df.unet.to_numpy()
print(f"   bound, undecided = all loss:     {pct(*stehman(y_hi * u, y_hi, h_all, N_h))}")
print(f"   bound, undecided = all not loss: {pct(*stehman(y_lo * u, y_lo, h_all, N_h))}")
if (y[np.isin(h, [2, 4])] == 1).sum() == 0:
    print(
        "   no decided point in stable forest or other is loss: omission could not be measured with this sample "
        "outside the possible-loss stratum (wording set before scoring)"
    )

print(
    "b) change maps on the same points (decided points, Stehman with the U-Net strata; same rule, not used for "
    "the area)"
)
for m, name in MAPS.items():
    mv = df[m].to_numpy()[dec]
    mapped = counts[m]["px"] * PX_HA
    if too_few:
        print(f"   {name:<16} mapped {mapped:>8.1f} ha  UA / PA not estimable (a stratum has < 2 decided points)")
        continue
    ua = pct(*stehman(y * mv, mv, h, N_h))
    pa = pct(*stehman(y * mv, y, h, N_h))
    print(
        f"   {name:<16} mapped {mapped:>8.1f} ha  points mapped as change {int(mv.sum()):>2} of {dec.sum()} "
        f"decided\n      UA {ua}\n      PA {pa}"
    )

print(
    "c) mapped areas (counts json): U-Net change "
    f"{counts['unet']['px'] * PX_HA:.1f} ha in {counts['unet']['patches']} patches >= 1 ha; 0.5 ha sensitivity "
    f"map {counts['unet_05ha']['px'] * PX_HA:.1f} ha in {counts['unet_05ha']['patches']} patches >= 0.5 ha"
)

print(
    "\nnotes: estimates assume undecided points are missing at random within a stratum; the greedy 100 m rule "
    "picks small isolated patches a bit more often (~1.2x), so the UA of change leans towards small patches; "
    "reference and map use the same sensor (S2) and the labeller knew ~40% of points were in the change stratum, "
    "so the UA of change is likely optimistic."
)

out = ROOT / "outputs" / f"{AOI}_change_refpoints_scored.csv"
df[["point_id", "stratum", "my_label_t1", "my_label_t2", "small", "ref"] + list(MAPS)].to_csv(out, index=False)
print(f"\nper point: {out.relative_to(ROOT)}")
