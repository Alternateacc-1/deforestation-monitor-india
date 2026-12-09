"""Score the label-rule check: share of the added pixels answered non-forest, against the rule set before labelling."""

import pandas as pd

from defmon.estimators import wilson
from defmon.paths import ROOT

AOI = "hasdeo_large"
SEASON = "t2"
MIN_DECIDED = 10  # unsure clause: fewer decided added points -> check fails
ACCEPT_SHARE = 0.70  # >= 70% of decided added points non-forest -> accept the new rule

key = pd.read_csv(ROOT / "reference" / f"{AOI}_{SEASON}_rulecheck_key.csv")
mine = pd.read_csv(ROOT / "reference" / f"{AOI}_{SEASON}_rulecheck_labelled.csv")
df = key.merge(mine[["point_id", "my_label"]], on="point_id")
assert len(df) == len(key) == len(mine) == 60
assert df["my_label"].isin(["forest", "non-forest", "unsure"]).all()


print("| group | points | forest | non-forest | unsure | decided | non-forest share of decided [95% Wilson] |")
print("|---|---|---|---|---|---|---|")
res = {}
for g in ["added", "old_nonforest", "old_forest"]:
    t = df[df.group == g]
    nf = int((t.my_label == "non-forest").sum())
    f = int((t.my_label == "forest").sum())
    u = int((t.my_label == "unsure").sum())
    n = nf + f
    lo, hi = wilson(nf, n)
    res[g] = (nf, n)
    share = f"{100 * nf / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" if n else "-"
    print(f"| {g} | {len(t)} | {f} | {nf} | {u} | {n} | {share} |")
# old_forest agreement = forest share of its decided points
nf, n = res["old_forest"]
lo, hi = wilson(n - nf, n)
print(
    f"\nold_forest agreement (forest share of decided): {n - nf} / {n} = {100 * (n - nf) / n:.1f}% "
    f"[{100 * lo:.1f}, {100 * hi:.1f}]"
)

# decision rule set before labelling, unsure clause first
nf, n = res["added"]
if n < MIN_DECIDED:
    print(
        f"\nDecision: check FAILS (only {n} of 20 added points decided, need {MIN_DECIDED}) "
        "-> stricter rule: WorldCover-tree px need DW < 0.1"
    )
elif nf / n >= ACCEPT_SHARE:
    print(
        f"\nDecision: {nf} / {n} = {100 * nf / n:.1f}% >= 70% "
        "-> accept the new rule as is (added px reported as a caveat)"
    )
else:
    print(f"\nDecision: {nf} / {n} = {100 * nf / n:.1f}% < 70% -> stricter rule: WorldCover-tree px need DW < 0.1")

# added points by DW, to see what the stricter rule would keep
a = df[df.group == "added"].sort_values("dw_trees")
print("\nadded points (sorted by DW trees):")
print(a[["point_id", "dw_trees", "my_label"]].to_string(index=False))
