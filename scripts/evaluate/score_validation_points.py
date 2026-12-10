"""Score the Hasdeo validation of the pilot pair, once, after the labels are committed.

Usage: python scripts/evaluate/score_validation_points.py <key csv> <strata json> <answers csv> <runner folder>
       <LightGBM change folder>

Rules: docs/PREREGISTRATION.md (2026-12-10 and 2026-12-11). Order: the "both models agree" verdict first (decided
counts only), then the user's accuracy of the U-Net change map, the loss area and the producer's accuracy (Stehman
2014), each with its unsure bounds. Every input is checked against the hashes the draw recorded.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from defmon import validation as V
from defmon.estimators import loss_area_ha, stehman, wilson
from defmon.paths import ROOT
from defmon.predict import sha256

Z = 1.96
PX_HA = 0.01  # one 10 m pixel


def num(x):
    return f"{round(x, 1) + 0.0:.1f}"  # + 0.0 turns -0.0 into 0.0


def ci(est, se, scale=100, unit="%"):
    return f"{scale * est:.1f}{unit} (95% CI {scale * (est - Z * se):.1f}-{scale * (est + Z * se):.1f})"


def main(key_path, strata_path, answers_path, runner, lgbm_folder):
    key_path, strata_path, answers_path, runner, lgbm_folder = map(
        Path, [key_path, strata_path, answers_path, runner, lgbm_folder]
    )
    out = ROOT / "outputs" / f"{key_path.stem.removesuffix('_key')}_scored.csv"
    if out.exists():
        raise SystemExit(f"stop: {out} already exists (the scoring runs once)")
    info = json.loads(strata_path.read_text())
    key = pd.read_csv(key_path, dtype={"stratum": str})
    ans = pd.read_csv(answers_path, dtype={"small_clearing": str}, keep_default_na=False)

    # --- the answers, the key and the maps belong together ---
    assert len(ans) == len(key) == 80 and set(ans.point_id) == set(key.point_id), "answers and key differ"
    df = key.merge(ans, on="point_id", suffixes=("", "_ans"))
    assert np.allclose(df.lat, df.lat_ans, atol=1e-6) and np.allclose(df.lon, df.lon_ans, atol=1e-6), "lat / lon differ"
    ok = {"forest", "non-forest", "unsure"}
    assert set(df.my_label_t1) <= ok and set(df.my_label_t2) <= ok, "answer outside forest / non-forest / unsure"
    assert set(df.small_clearing) <= {"", "1"}, "small_clearing should be blank or 1"
    maps = {
        "change": runner / V.RUNNER_FILES["change"],
        "lgbm": lgbm_folder / V.LGBM_CHANGE,
        "p_before": runner / V.RUNNER_FILES["p_before"],
        "p_after": runner / V.RUNNER_FILES["p_after"],
    }
    for path in maps.values():
        assert sha256(path) == info["sha256"][path.name], f"{path.name} is not the map the sample was drawn from"
    r, c = df.row.to_numpy(), df.col.to_numpy()
    at = {}
    for name, path in maps.items():
        with rasterio.open(path) as src:
            at[name] = src.read(1)[r, c]
    # each point's stratum again from the map values (stratum 3 counts as 4 if it was merged)
    u, lg = at["change"] == 1, at["lgbm"] == 1
    fb, fa = at["p_before"] > 0.5, at["p_after"] > 0.5
    again = np.where(u & lg, "1a", np.where(u, "1b", np.where(fb & fa, "2", np.where(fb, "3", "4"))))
    if "3" not in info["N_h"]:
        again[again == "3"] = "4"
    assert (at["change"] != 255).all() and (again == df.stratum.to_numpy()).all(), "key strata and maps disagree"

    df["small"] = df.small_clearing == "1"
    df["ref"] = [V.reference(a, b, s) for a, b, s in zip(df.my_label_t1, df.my_label_t2, df.small)]
    N_h = {h: n for h, n in info["N_h"].items() if n > 0}  # strata without pixels take no part
    ref, strata = df.ref.to_numpy(), df.stratum.to_numpy()
    mapped_ha = (info["N_h"].get("1a", 0) + info["N_h"].get("1b", 0)) * PX_HA
    no_change = mapped_ha == 0

    print("Hasdeo validation, Dec 2024-Jan 2025 -> Dec 2025-Jan 2026, models-v2, one labeller")
    print(f"  answers {answers_path.name} sha256 {sha256(answers_path)}")
    print(f"  key sha256 {sha256(key_path)}, strata json sha256 {sha256(strata_path)}")
    print(f"  U-Net change map sha256 {info['sha256'][maps['change'].name]} ({info['release_tag']})")

    # --- 1) "both models agree" test: verdict first ---
    print("\n1) Both models agree (1a vs 1b)")
    if no_change:
        print("   no change mapped: no test")
    else:
        t = V.agreement_test(ref, strata)
        print(f"   verdict: {t['verdict']}")
        for h in ("1a", "1b"):
            k, n, und = t[h]["loss"], t[h]["n"], t[h]["undecided"]
            lo, hi = wilson(k, n)
            share = f"{100 * k / n:.1f}%, 95% Wilson {num(100 * lo)}-{num(100 * hi)}" if n else "no decided point"
            print(f"   {h}: {k} of {n} decided points loss ({share}); undecided {und}")
        if "smallest_reachable_p" in t:
            print(f"   smallest reachable one-sided p: {t['smallest_reachable_p']:.4f}")
        if "p" in t:
            lf = t["least_favourable"]
            print(
                f"   difference in loss share (1a - 1b): {100 * t['difference']:.1f} points; "
                f"Fisher one-sided p = {t['p']:.4f}"
            )
            print(
                f"   least favourable (1a undecided = not loss, 1b undecided = loss): difference "
                f"{100 * lf['difference']:.1f} points, p = {lf['p']:.4f} (does not change the verdict)"
            )
        print('   scope: "for the Hasdeo dj2025 -> dj2026 map of models-v2, one labeller"')

    # --- 2) user's accuracy of the U-Net change map ---
    print("\n2) User's accuracy of the U-Net change map (1a + 1b)")
    if no_change:
        print("   no change mapped: not estimated")
    else:
        ua = V.change_ua(ref, strata, N_h)
        if ua["estimate"] is not None:
            print(f"   {ci(ua['estimate'], ua['se'])}")
        else:
            print("   not estimable (1a or 1b has < 2 decided points)")
            for h, (lo, hi) in ua["wilson"].items():
                k, n = ua["strata"][h]["loss"], ua["strata"][h]["n"]
                print(
                    f"   {h}: {k}/{n}, 95% Wilson {num(100 * lo)}-{num(100 * hi)}" if n else f"   {h}: 0 decided points"
                )
        b = ua["bounds"]
        print(
            f"   bounds: undecided = loss {100 * b['undecided_loss']:.1f}%, "
            f"= not loss {100 * b['undecided_not_loss']:.1f}%"
        )

    # --- 3) loss area ---
    print(
        f"\n3) Loss area (whole valid grid {sum(N_h.values()) * PX_HA:,.1f} ha; mapped U-Net change {mapped_ha:.1f} ha)"
    )
    dec = ~np.isnan(ref)
    n_dec = {h: int((dec & (strata == h)).sum()) for h in N_h}
    too_few = [h for h in N_h if n_dec[h] < 2]
    total_ha = sum(N_h.values()) * PX_HA
    if not too_few:
        est, se = loss_area_ha(ref[dec], strata[dec], N_h, PX_HA)
        print(f"   estimated loss {ci(est, se, 1, ' ha')} against {mapped_ha:.1f} ha mapped")
    else:
        print(f"   not estimable: stratum {', '.join(too_few)} has < 2 decided points (empty-stratum rule)")
        keep = {h: n for h, n in N_h.items() if h not in too_few}
        sub = dec & np.isin(strata, list(keep))
        if keep:
            est, se = loss_area_ha(ref[sub], strata[sub], keep, PX_HA)
            print(f"   within strata {', '.join(keep)} only (NOT the total loss area): {ci(est, se, 1, ' ha')}")
    hi = total_ha * V.weighted_share(np.where(np.isnan(ref), 1.0, ref), strata, N_h)
    lo = total_ha * V.weighted_share(np.where(np.isnan(ref), 0.0, ref), strata, N_h)
    print(f"   bounds: undecided = loss {hi:.1f} ha, = not loss {lo:.1f} ha")

    # --- 4) producer's accuracy, only if estimable ---
    print("\n4) Producer's accuracy of the U-Net change map")
    y, h = ref[dec], strata[dec]
    if too_few or (y == 1).sum() == 0:
        print("   not estimable (a stratum has < 2 decided points, or no decided point is loss)")
    else:
        mapped = np.isin(h, ["1a", "1b"]).astype(float)
        print(f"   {ci(*stehman(y * mapped, y, h, N_h))}")

    # --- per stratum and caveats ---
    print("\nper stratum: pixels, points, decided, loss, undecided, small-clearing ticks")
    for s, n in info["N_h"].items():
        d = df[df.stratum == s]
        print(
            f"   {s:<2} {n:>10,} px  n {len(d):>2}  decided {int(d.ref.notna().sum()):>2}  "
            f"loss {int((d.ref == 1).sum()):>2}  undecided {int(d.ref.isna().sum()):>2}  ticks {int(d.small.sum())}"
        )
    print(f"not covered (no valid data in a season): {info['not_covered_px'] * PX_HA:,.1f} ha")
    print(f"fallbacks: {info['fallbacks'] or 'none'}; 1a-1b pairs closer than 100 m: {info['pairs_1a_1b_under_100m']}")
    print(
        "caveats: the Dec 2024-Jan 2025 season was a training season of models-v2, so the before map is in-sample (the "
        "Phase-1 pattern came from out-of-fold maps); greedy spacing gives only roughly equal inclusion, and a 1a-1b "
        "pair closer than 100 m hints that both points are mapped change; one labeller who knew the hypothesis, "
        "the grid and the Phase-1 points; estimates assume undecided points are missing at random within a stratum."
    )
    df[["point_id", "stratum", "my_label_t1", "my_label_t2", "small", "ref"]].to_csv(out, index=False)
    print(f"\nper point: {out}")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit(
            "usage: score_validation_points.py <key> <strata json> <answers> <runner folder> <lgbm folder>"
        )
    main(*sys.argv[1:])
