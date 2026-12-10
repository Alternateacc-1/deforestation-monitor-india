"""Hasdeo validation of the pilot pair Dec 2024-Jan 2025 -> Dec 2025-Jan 2026: checks, strata, draw, scoring.

Rules: docs/PREREGISTRATION.md, blocks of 2026-12-10 (design) and 2026-12-11 (how it is drawn). Nothing here prints;
the scripts decide what is shown.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

from defmon.estimators import stehman, wilson
from defmon.predict import read_hash_list, sha256
from defmon.seasons import COMPOSITES_V1

AOI = "hasdeo_large"
BEFORE, AFTER = "dj2025", "dj2026"
PREFIX = f"{AOI}_{BEFORE}_{AFTER}"
TAG_START = "pilot-2026-hasdeo-"
# runner release files the draw reads
RUNNER_FILES = {
    "change": f"{PREFIX}_change.tif",
    "p_before": f"{AOI}_{BEFORE}_forest_prob.tif",
    "p_after": f"{AOI}_{AFTER}_forest_prob.tif",
    "after_composite": f"{AOI}_{AFTER}_composite.tif",
}
# the one pilot run the sample is drawn from (its maps passed the pre-registered laptop / runner comparison)
PILOT = {
    "tag": "pilot-2026-hasdeo-48653860770",
    "commit": "e5bb96547ee5fc80d875cf4e7bf73069e544b259",
    "before_file": "hasdeo_large_t2_composite.tif",  # released Dec 2024 - Jan 2025 composite (composites-v1)
    "before_hashes": COMPOSITES_V1,
}
LGBM_MODEL = "lgbm_all_v2"
LGBM_CHANGE = f"{PREFIX}_lgbm_change.tif"
LGBM_RECORD = f"{PREFIX}_lgbm_change.json"

# page text for the second season, word for word as pre-registered
PAGE_TEXT_AFTER = (
    "For Dec 2025-Jan 2026 the Sentinel-2 chips decide. The Esri view is undated and may be older: use it for "
    "context only. If the chips cannot show the state, answer unsure."
)
SEED = 20261210
PLAN = {"1a": 20, "1b": 20, "2": 15, "3": 15, "4": 10}  # drawn in this order
CODES = {"1a": 11, "1b": 12, "2": 2, "3": 3, "4": 4}  # values in the strata array; 0 = not covered
MIN_DIST = 100  # metres, every pair unless said otherwise below
FALLBACK_DIST = 50  # only between two points of 1a, or two points of 1b, after that stratum's fallback
DIST_1A_1B = 30  # between a 1a and a 1b point
MIN_PX_POSSIBLE = 2000  # a smaller possible-loss stratum is merged into 4 before the draw


def reference(t1, t2, small):
    # word for word the Phase-1 rule (scripts/evaluate/score_change_points.py): 1 = loss, 0 = not loss, NaN = undecided
    if t1 == "non-forest" or t2 == "forest":
        return 0.0
    if t1 == "forest" and t2 == "non-forest":
        return 0.0 if small else 1.0
    return np.nan  # (forest, unsure), (unsure, non-forest), (unsure, unsure)


def check_runner(folder):
    """Check that the runner files are the pinned pilot's: release SHA256SUMS, run_manifest.json, tag, commit and
    before composite. Returns the manifest and {file name: sha256}. Stops on any difference.
    """
    folder = Path(folder)
    sums = read_hash_list(folder / "SHA256SUMS")
    if sha256(folder / "run_manifest.json") != sums["run_manifest.json"]:
        raise ValueError("run_manifest.json differs from the release SHA256SUMS")
    manifest = json.loads((folder / "run_manifest.json").read_text())
    run_id = manifest["github_run"]["GITHUB_RUN_ID"]
    if manifest["release_tag"] != TAG_START + run_id or manifest["aoi"] != AOI:
        raise ValueError("run_manifest.json is not a Hasdeo 2026 pilot")
    pilot = PILOT  # read at call time (the tests put a synthetic pilot here)
    if manifest["release_tag"] != pilot["tag"] or manifest["code"]["commit"] != pilot["commit"]:
        raise ValueError("run_manifest.json is not the pinned pilot run")
    source = manifest["before"]["source"]
    if (
        source["file"] != pilot["before_file"]
        or source["sha256"] != read_hash_list(pilot["before_hashes"])[source["file"]]
    ):
        raise ValueError("the pilot's before composite is not the released one")
    if manifest["before"]["season"] != BEFORE or manifest["after"]["season"] != AFTER:
        raise ValueError("run_manifest.json is not the pair dj2025 -> dj2026")
    if manifest["code"]["dirty"] is not False or manifest["gate"] != "PASS":
        raise ValueError("the pilot ran with uncommitted code or without a PASS gate")
    hashes = {}
    for name in RUNNER_FILES.values():
        got = sha256(folder / name)
        if got != sums[name] or got != manifest["files"][name]["sha256"]:
            raise ValueError(f"{name}: sha256 differs from the release")
        hashes[name] = got
    return manifest, hashes


def pilot_items(season, manifest):
    """The Sentinel-2 items the pilot maps were made from, with the fields that are compared.

    dj2026: the runner's search in its checked manifest (id, datetime, cloud_cover, processing_baseline, updated).
    dj2025: the released composite's list in docs/manifest_hasdeo_large.json (season t2; that list has no `updated`).
    """
    if season == AFTER:
        return manifest["after"]["estimate"]["items"]
    if season == BEFORE:
        phase1 = Path(__file__).resolve().parents[2] / "docs" / "manifest_hasdeo_large.json"
        items = json.loads(phase1.read_text())["sentinel2"]["t2"]["items"]
        return [{k: it[k] for k in ["id", "datetime", "cloud_cover", "processing_baseline"]} for it in items]
    raise ValueError(f"{season} is not a season of the pilot pair")


def items_match(found, expected):
    """True if both lists hold the same items with equal values in every field of `expected`, sorted by id."""
    fields = ["id"] + sorted({k for it in expected for k in it} - {"id"})  # id first, so rows sort by id

    def rows(items):
        return sorted([it.get(k) for k in fields] for it in items)

    return rows(found) == rows(expected)


def check_before_composite(path, manifest):
    """The Dec 2024-Jan 2025 composite must be the file the pilot used (sha256 in its manifest)."""
    got = sha256(path)
    if got != manifest["before"]["source"]["sha256"]:
        raise ValueError(f"{Path(path).name}: sha256 differs from the pilot's before composite")
    return got


def make_strata(u_change, l_change, p_before, p_after, valid):
    """Stratum of every pixel (CODES), 0 outside the valid area.

    u_change / l_change: U-Net and LightGBM 1 ha change maps (1 change, 0 none, 255 no data); p_*: U-Net forest
    scores; valid: pixels with all 6 bands in both composites.
    """
    frame = u_change != 255
    if not np.array_equal(frame, valid):
        raise ValueError("the change map's valid area is not the pixels valid in both composites")
    if not np.array_equal(l_change != 255, frame):
        raise ValueError("the two change maps have different valid areas")
    if np.isnan(p_before[frame]).any() or np.isnan(p_after[frame]).any():
        raise ValueError("a forest score is missing inside the valid area")
    if not (np.isin(u_change[frame], [0, 1]).all() and np.isin(l_change[frame], [0, 1]).all()):
        raise ValueError("a change map has a value other than 0, 1 or 255")
    u, lg = u_change == 1, l_change == 1
    forest_before, forest_after = p_before > 0.5, p_after > 0.5
    if (u & forest_after).any():
        raise ValueError("a change pixel has a forest score above 0.5 after")  # the change rule needs <= 0.25
    strata = np.zeros(u_change.shape, "uint8")
    strata[frame] = CODES["4"]
    strata[frame & forest_before & ~forest_after & ~u] = CODES["3"]
    strata[frame & forest_before & forest_after] = CODES["2"]
    strata[u & lg] = CODES["1a"]
    strata[u & ~lg] = CODES["1b"]
    return strata


def pair_dist(a, b, dist):
    """Smallest allowed distance between a point of stratum a and one of stratum b."""
    if a == b and a in ("1a", "1b"):
        return dist[a]  # 100 m, or 50 m after that stratum's fallback
    if {a, b} == {"1a", "1b"}:
        return DIST_1A_1B
    return MIN_DIST


def draw_sample(strata, transform, rng):
    """The pre-registered draw. Returns the 80 points (row, col, stratum) in shuffled order and a dict of facts
    for the strata json. `strata` is not changed (a merge works on a copy).
    """
    strata = strata.copy()
    plan = dict(PLAN)
    dist = {"1a": MIN_DIST, "1b": MIN_DIST}
    picked, fallbacks, skipped = [], {}, {}

    def centre(r, c):
        # pixel centre in grid metres (north-up grid)
        return transform.c + (c + 0.5) * transform.a, transform.f + (r + 0.5) * transform.e

    def take(h, n, attempt):
        # one greedy pass: the pixels of h in a new random order; a pixel is kept if it keeps every pair distance
        # to all points picked so far (other strata and earlier points of h) and to the ones kept in this pass
        rows, cols = np.nonzero(strata == CODES[h])
        xy = np.array([centre(r, c) for r, c, _ in picked]).reshape(-1, 2)
        need = np.array([pair_dist(h, s, dist) for _, _, s in picked], float)
        got, n_skipped = [], 0
        for i in rng.permutation(len(rows)):
            if len(got) == n:
                break
            p = np.array(centre(rows[i], cols[i]))
            if len(xy) and (np.hypot(*(xy - p).T) < need).any():
                n_skipped += 1
                continue
            got.append((int(rows[i]), int(cols[i]), h))
            xy = np.vstack([xy, p])
            need = np.append(need, pair_dist(h, h, dist))
        skipped[attempt] = n_skipped
        return got

    def change_stratum(h, n):
        # 100 m; if short, a new attempt at 50 m inside the stratum; then all that fit
        if not (strata == CODES[h]).any():
            fallbacks[h] = "no pixels"
            return []
        got = take(h, n, f"{h}_100m")
        if len(got) < n:
            dist[h] = FALLBACK_DIST
            got = take(h, n, f"{h}_50m")
            fallbacks[h] = f"{FALLBACK_DIST} m inside the stratum"
        return got

    def merge_3(reason):
        strata[strata == CODES["3"]] = CODES["4"]
        plan["4"] += plan.pop("3")
        fallbacks["3"] = f"merged into 4 ({reason})"

    # (i) possible loss too small -> merged into 4 before any draw
    if (strata == CODES["3"]).sum() < MIN_PX_POSSIBLE:
        merge_3(f"< {MIN_PX_POSSIBLE} px")

    # (ii) 1a, its shortfall to 1b; (iii) 1b
    got = change_stratum("1a", plan["1a"])
    picked += got
    plan["1b"] += plan["1a"] - len(got)
    plan["1a"] = len(got)
    got = change_stratum("1b", plan["1b"])
    picked += got
    rest = plan["1b"] - len(got)
    plan["1b"] = len(got)

    # (iv) 1b's shortfall back to 1a: the first 1a points stay, new ones are added at 1a's distance (50 m retry)
    if rest and (strata == CODES["1a"]).any():
        got = take("1a", rest, f"1a_topup_{dist['1a']}m")
        if len(got) < rest and dist["1a"] == MIN_DIST:
            dist["1a"] = FALLBACK_DIST
            got = take("1a", rest, "1a_topup_50m")
        fallbacks["1a_topup"] = f"{len(got)} of {rest} added at {dist['1a']} m"
        picked += got
        plan["1a"] += len(got)
        rest -= len(got)

    # (v) / (vi) what still does not fit goes equally to 2, 3, 4 (remainder in that order)
    if plan["1a"] + plan["1b"] == 0:
        fallbacks["change"] = "no change mapped"
    if rest:
        left = [h for h in ("2", "3", "4") if h in plan]
        for k, h in enumerate(left):
            plan[h] += rest // len(left) + (1 if k < rest % len(left) else 0)
        fallbacks["change_short"] = f"{rest} points shared to {', '.join(left)}"

    # (vii) - (ix)
    got = take("2", plan["2"], "2")
    if len(got) < plan["2"]:
        raise RuntimeError("stop: a stratum could not take its planned points; nothing written")
    picked += got
    if "3" in plan:
        got = take("3", plan["3"], "3")
        if len(got) < plan["3"]:
            merge_3("points did not fit")
            skipped["3_failed_attempt"] = skipped.pop("3")
        else:
            picked += got
    got = take("4", plan["4"], "4")
    if len(got) < plan["4"]:
        raise RuntimeError("stop: a stratum could not take its planned points; nothing written")
    picked += got
    assert len(picked) == sum(PLAN.values())

    # 1a-1b pairs closer than 100 m (each such pair hints that both points are mapped change)
    a = np.array([centre(r, c) for r, c, s in picked if s == "1a"]).reshape(-1, 2)
    b = np.array([centre(r, c) for r, c, s in picked if s == "1b"]).reshape(-1, 2)
    close = int((np.hypot(*(a[:, None, :] - b[None, :, :]).transpose(2, 0, 1)) < MIN_DIST).sum())

    order = rng.permutation(len(picked))  # same rng, so the id order follows from the whole draw
    facts = {
        "n_h": plan,
        "N_h": {h: int((strata == CODES[h]).sum()) for h in plan},  # after any merge
        "fallbacks": fallbacks,
        "skipped_by_distance": skipped,
        "distance_m": {"1a": dist["1a"], "1b": dist["1b"], "1a_1b": DIST_1A_1B, "other": MIN_DIST},
        "pairs_1a_1b_under_100m": close,
    }
    return [picked[i] for i in order], facts


# --- scoring (runs once, after the labels are committed) ---
ALPHA = 0.05


def counts(ref, strata, h):
    """Decided points, loss points and undecided points of stratum h."""
    r = ref[strata == h]
    return {"n": int((~np.isnan(r)).sum()), "loss": int(np.nansum(r)), "undecided": int(np.isnan(r).sum())}


def agreement_test(ref, strata):
    """The pre-registered "both models agree" test (1a vs 1b). ref: 1 / 0 / NaN per point; strata: per point.

    Testability is decided from the decided counts only, before the 2 x 2 table is built.
    """
    a, b = counts(ref, strata, "1a"), counts(ref, strata, "1b")
    out = {"1a": a, "1b": b}
    if a["n"] < 2 or b["n"] < 2:
        out["verdict"] = "not testable this year"
        return out
    _, best = fisher_exact([[a["n"], 0], [0, b["n"]]], alternative="greater")  # all 1a loss, all 1b not loss
    out["smallest_reachable_p"] = best
    if best >= ALPHA:
        out["verdict"] = "not testable this year"
        return out
    _, p = fisher_exact([[a["loss"], a["n"] - a["loss"]], [b["loss"], b["n"] - b["loss"]]], alternative="greater")
    share_a, share_b = a["loss"] / a["n"], b["loss"] / b["n"]
    if p < ALPHA and share_a > share_b:
        out["verdict"] = "supported"
    elif share_a > share_b:
        out["verdict"] = "consistent, not detected with this sample"
    else:
        out["verdict"] = "does not support"
    out["difference"], out["p"] = share_a - share_b, p
    # least favourable: undecided 1a points as not loss, undecided 1b points as loss (never changes the verdict)
    na, nb = a["n"] + a["undecided"], b["n"] + b["undecided"]
    table = [[a["loss"], na - a["loss"]], [b["loss"] + b["undecided"], nb - b["loss"] - b["undecided"]]]
    _, p_lf = fisher_exact(table, alternative="greater")
    out["least_favourable"] = {"difference": a["loss"] / na - (b["loss"] + b["undecided"]) / nb, "p": p_lf}
    return out


def weighted_share(values, strata, N_h):
    """Pixel-weighted mean of the per-stratum means (estimate only; used for the unsure bounds)."""
    return sum(N * values[strata == h].mean() for h, N in N_h.items()) / sum(N_h.values())


def change_ua(ref, strata, N_h):
    """User's accuracy of the U-Net change map (1a + 1b, Stehman), or "not estimable" with Wilson per stratum.

    Strata without pixels take no part. Bounds: undecided points set to loss / to not loss, estimate only.
    """
    change = {h: N_h[h] for h in ("1a", "1b") if N_h.get(h, 0) > 0}
    inside = np.isin(strata, list(change))
    r, s = ref[inside], strata[inside]
    out = {"strata": {h: counts(ref, strata, h) for h in change}}
    out["bounds"] = {
        "undecided_loss": weighted_share(np.where(np.isnan(r), 1.0, r), s, change),
        "undecided_not_loss": weighted_share(np.where(np.isnan(r), 0.0, r), s, change),
    }
    if all(c["n"] >= 2 for c in out["strata"].values()):
        dec = ~np.isnan(r)
        out["estimate"], out["se"] = stehman(r[dec], None, s[dec], change)
    else:
        out["estimate"] = None  # not estimable
        out["wilson"] = {h: wilson(c["loss"], c["n"]) for h, c in out["strata"].items()}
    return out
