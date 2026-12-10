"""The Hasdeo validation code on synthetic maps: strata, every path of the draw, spacing per pair, the sampler and
the scorer end to end (with made-up answers), the test verdicts and the page text.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine

from defmon import validation as V
from defmon.predict import FILE_BANDS, sha256

REPO = Path(__file__).resolve().parents[1]
SIZE = 300  # 3 x 3 km at 10 m
LEFT, TOP = 672070, 2540810
TF = Affine(10, 0, LEFT, 0, -10, TOP)
C = V.CODES


def base_strata(big3=False):
    """2 on the left, 4 on the right, 3 as a 50 x 50 block (or an 800 m wide strip), three 40 x 40 blocks each of
    1a and 1b, last column 0."""
    s = np.full((SIZE, SIZE), C["4"], "uint8")
    s[:, :150] = C["2"]
    if big3:
        s[:, 160:240] = C["3"]
    else:
        s[:50, 160:210] = C["3"]
    for r in (0, 100, 200):
        s[r : r + 40, :40] = C["1a"]
        s[r : r + 40, 100:140] = C["1b"]
    s[:, -1] = 0
    return s


def draw(strata, seed=V.SEED):
    return V.draw_sample(strata, TF, np.random.default_rng(seed))


def check_points(points, facts, strata):
    """80 points, each on a pixel of its stratum (3 counted as 4 after a merge), every pair far enough apart."""
    assert len(points) == 80 and sum(facts["n_h"].values()) == 80
    merged = "3" not in facts["n_h"]
    for r, c, h in points:
        code = strata[r, c]
        assert code == C[h] or (merged and h == "4" and code == C["3"])
    for h, n in facts["n_h"].items():
        assert sum(1 for p in points if p[2] == h) == n
    dist = {"1a": facts["distance_m"]["1a"], "1b": facts["distance_m"]["1b"]}
    xy = np.array([[LEFT + (c + 0.5) * 10, TOP - (r + 0.5) * 10] for r, c, _ in points])
    for i in range(len(points)):
        for j in range(i):
            d = np.hypot(*(xy[i] - xy[j]))
            assert d >= V.pair_dist(points[i][2], points[j][2], dist) - 1e-9


def test_normal_draw_follows_the_plan():
    s = base_strata()
    points, facts = draw(s)
    check_points(points, facts, s)
    assert facts["n_h"] == V.PLAN and facts["fallbacks"] == {}
    assert facts["N_h"]["1a"] == 3 * 1600 and facts["N_h"]["3"] == 2500
    assert draw(s)[0] == points  # same seed, same draw
    order = [h for _, _, h in points]
    assert order != sorted(order)  # shuffled


def test_1a_short_gives_its_points_to_1b():
    s = base_strata()
    s[s == C["1a"]] = C["2"]
    s[:12, :12] = C["1a"]  # 120 m square: fewer than 20 points even at 50 m
    s[:, 100:150][s[:, 100:150] == C["2"]] = C["1b"]  # a long 1b strip
    points, facts = draw(s)
    check_points(points, facts, s)
    n = facts["n_h"]
    assert facts["fallbacks"]["1a"].startswith("50 m") and n["1a"] < 20 and n["1b"] == 40 - n["1a"]
    assert n["2"] == 15 and n["3"] == 15 and n["4"] == 10


def test_1b_short_tops_up_1a_and_keeps_the_first_points():
    s = base_strata()
    s[s == C["1b"]] = C["2"]
    s[150:162, 100:112] = C["1b"]  # small 1b square
    s[:, :40][s[:, :40] == C["2"]] = C["1a"]  # a long 1a strip
    points, facts = draw(s)
    check_points(points, facts, s)
    n = facts["n_h"]
    assert n["1b"] < 20 and n["1a"] == 40 - n["1b"] and "1a_topup" in facts["fallbacks"]
    assert "1a" not in facts["fallbacks"]  # first pass fitted at 100 m, top-up at 100 m too
    assert facts["distance_m"]["1a"] == 100


def test_both_short_share_the_rest_to_2_3_4():
    s = base_strata(big3=True)
    s[(s == C["1a"]) | (s == C["1b"])] = C["2"]
    s[:6, :6] = C["1a"]
    s[60:66, 60:66] = C["1b"]
    points, facts = draw(s)
    check_points(points, facts, s)
    n = facts["n_h"]
    rest = 40 - n["1a"] - n["1b"]
    assert n["2"] - 15 == rest // 3 + (rest % 3 > 0) and n["4"] - 10 == rest // 3
    assert n["3"] - 15 == rest // 3 + (rest % 3 > 1)


def test_small_possible_loss_is_merged_before_the_draw():
    s = base_strata()
    s[s == C["3"]] = C["4"]
    s[:40, 160:200] = C["3"]  # 1600 px < 2000
    points, facts = draw(s)
    check_points(points, facts, s)
    assert "3" not in facts["n_h"] and facts["n_h"]["4"] == 25 and "< 2000 px" in facts["fallbacks"]["3"]
    assert facts["N_h"]["4"] == int(((s == C["4"]) | (s == C["3"])).sum())


def test_possible_loss_that_cannot_take_its_points_is_merged():
    s = base_strata()
    s[(s == C["1a"]) | (s == C["1b"])] = C["2"]  # no change: 3 must take 15 + 13 points in a 500 m square
    points, facts = draw(s)
    check_points(points, facts, s)
    assert facts["fallbacks"]["change"] == "no change mapped"
    assert "3" not in facts["n_h"] and "did not fit" in facts["fallbacks"]["3"]
    assert facts["n_h"] == {"1a": 0, "1b": 0, "2": 29, "4": 51}


def test_no_change_split():
    s = base_strata(big3=True)
    s[(s == C["1a"]) | (s == C["1b"])] = C["2"]
    points, facts = draw(s)
    check_points(points, facts, s)
    assert facts["n_h"] == {"1a": 0, "1b": 0, "2": 29, "3": 28, "4": 23}


def test_1a_empty_gives_40_to_1b():
    s = base_strata()
    s[s == C["1a"]] = C["2"]
    s[:, 100:150][s[:, 100:150] == C["2"]] = C["1b"]
    points, facts = draw(s)
    check_points(points, facts, s)
    assert facts["n_h"]["1a"] == 0 and facts["n_h"]["1b"] == 40 and facts["fallbacks"]["1a"] == "no pixels"


def test_stop_when_stable_forest_is_too_small():
    s = base_strata()
    s[s == C["2"]] = C["4"]
    s[:5, 60:65] = C["2"]
    with pytest.raises(RuntimeError, match="nothing written"):
        draw(s)


def test_close_pairs_are_counted():
    s = np.full((SIZE, SIZE), C["4"], "uint8")
    s[:, :100] = C["2"]
    s[200:300, 200:300] = C["1b"]
    s[200:300, 200:300][::3, ::3] = C["1a"]  # 1a pixels inside 1b: many 1a-1b pairs under 100 m
    s[:60, 110:170] = C["3"]
    points, facts = draw(s)
    check_points(points, facts, s)
    assert facts["pairs_1a_1b_under_100m"] > 0


# --- strata from maps ---
def maps():
    u = np.zeros((SIZE, SIZE), "uint8")
    lg = np.zeros((SIZE, SIZE), "uint8")
    pb = np.full((SIZE, SIZE), 0.1, "float32")
    pa = np.full((SIZE, SIZE), 0.1, "float32")
    pb[:, :150] = pa[:, :150] = 0.9  # forest on the left
    for r in (0, 100, 200):  # clearings: U-Net change in both blocks, LightGBM in the left one
        pa[r : r + 40, :40] = pa[r : r + 40, 100:140] = 0.05
        u[r : r + 40, :40] = u[r : r + 40, 100:140] = 1
        lg[r : r + 40, :40] = 1
    pa[250:300, :60] = 0.4  # possible loss
    valid = np.ones((SIZE, SIZE), bool)
    valid[:, -1] = False
    for m in (u, lg):
        m[~valid] = 255
    pb[~valid] = pa[~valid] = np.nan
    return u, lg, pb, pa, valid


def test_strata_from_maps():
    u, lg, pb, pa, valid = maps()
    s = V.make_strata(u, lg, pb, pa, valid)
    assert (s[~valid] == 0).all() and (s[valid] > 0).all()
    assert ((s == C["1a"]) == ((u == 1) & (lg == 1))).all() and ((s == C["1b"]) == ((u == 1) & (lg == 0))).all()
    assert (s[250:300, :60] == C["3"]).all() and (s[150, 50] == C["2"]) and (s[150, 200] == C["4"])


@pytest.mark.parametrize("broken", ["valid", "lgbm_mask", "nan", "value", "forest_after"])
def test_strata_checks(broken):
    u, lg, pb, pa, valid = maps()
    if broken == "valid":
        valid[0, 0] = False
    elif broken == "lgbm_mask":
        lg[5, 5] = 255
    elif broken == "nan":
        pa[150, 50] = np.nan
    elif broken == "value":
        u[150, 50] = 2
    else:
        pa[0, 0] = 0.9
    with pytest.raises(ValueError):
        V.make_strata(u, lg, pb, pa, valid)


# --- sampler and scorer end to end, on synthetic files ---
def write(path, data, nodata=None, bands=None):
    count = 1 if data.ndim == 2 else data.shape[0]
    profile = {"driver": "GTiff", "height": SIZE, "width": SIZE, "count": count, "dtype": data.dtype}
    with rasterio.open(path, "w", crs="EPSG:32644", transform=TF, nodata=nodata, **profile) as dst:
        dst.write(data if data.ndim == 3 else data[None])
        if bands:
            dst.descriptions = tuple(bands)


def synthetic_pilot(tmp_path):
    u, lg, pb, pa, valid = maps()
    runner, lgbm, sheets, root = (tmp_path / n for n in ["runner", "lgbm", "sheets", "root"])
    for f in (runner, lgbm, root / "data", root / "outputs"):
        f.mkdir(parents=True)
    comp = np.full((6, SIZE, SIZE), 0.2, "float32")
    comp[:, ~valid] = np.nan
    before = tmp_path / "hasdeo_large_t2_composite.tif"
    after_name = V.RUNNER_FILES["after_composite"]
    write(before, comp, bands=FILE_BANDS)
    write(runner / after_name, comp, bands=FILE_BANDS)
    write(runner / V.RUNNER_FILES["change"], u, nodata=255)
    write(runner / V.RUNNER_FILES["p_before"], pb)
    write(runner / V.RUNNER_FILES["p_after"], pa)
    write(lgbm / V.LGBM_CHANGE, lg, nodata=255)
    files = {n: {"sha256": sha256(runner / n)} for n in V.RUNNER_FILES.values()}
    manifest = {
        "aoi": V.AOI,
        "release_tag": "pilot-2026-hasdeo-123",
        "github_run": {"GITHUB_RUN_ID": "123"},
        "before": {"season": "dj2025", "source": {"sha256": sha256(before)}},
        "after": {"season": "dj2026"},
        "code": {"commit": "abc", "dirty": False},
        "gate": "PASS",
        "files": files,
    }
    (runner / "run_manifest.json").write_text(json.dumps(manifest))
    sums = {n: f["sha256"] for n, f in files.items()} | {"run_manifest.json": sha256(runner / "run_manifest.json")}
    (runner / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))
    record = {
        "release_tag": "pilot-2026-hasdeo-123",
        "inputs": {before.name: sha256(before), after_name: files[after_name]["sha256"], "lgbm_all_v2.txt": "0" * 64},
        "lightgbm_version": "test",
        "output": {V.LGBM_CHANGE: sha256(lgbm / V.LGBM_CHANGE)},
    }
    (lgbm / V.LGBM_RECORD).write_text(json.dumps(record))
    return runner, before, lgbm, sheets, root


def run(script, root, *args):
    env = {**os.environ, "DEFMON_ROOT": str(root), "PYTHONPATH": str(REPO / "src")}
    return subprocess.run(
        [sys.executable, str(REPO / script), *map(str, args)], env=env, capture_output=True, text=True
    )


SAMPLER = "scripts/evaluate/sample_validation_points.py"


def test_sampler_and_scorer_end_to_end(tmp_path):
    runner, before, lgbm, sheets, root = synthetic_pilot(tmp_path)
    done = run(SAMPLER, root, runner, before, lgbm, sheets, 1)
    assert done.returncode == 0, done.stderr
    # stdout: the fixed plan, the seed, two checksums and paths, nothing computed from the maps
    lines = done.stdout.splitlines()
    assert lines[0] == "80 points (planned 1a 20 / 1b 20 / 2 15 / 3 15 / 4 10), seed 20261210"
    assert re.fullmatch(r"  U-Net change map sha256 [0-9a-f]{64}", lines[1])
    assert re.fullmatch(r"  LightGBM change map sha256 [0-9a-f]{64}", lines[2])
    assert lines[3].startswith("  key + strata") and lines[4].startswith("  blind sheet: ") and len(lines) == 5
    assert done.stderr == ""

    stem = "hasdeo_large_dj2025_dj2026_9b_draw1"
    key = pd.read_csv(root / "data" / f"{stem}_key.csv", dtype={"stratum": str})
    sheet = pd.read_csv(sheets / f"{stem}_to_label.csv")
    info = json.loads((root / "data" / f"{stem}_strata.json").read_text())
    assert sheet.columns.tolist() == ["point_id", "lat", "lon", "my_label_t1", "my_label_t2", "small_clearing"]
    assert sheet.point_id.tolist() == key.point_id.tolist() == list(range(1, 81))
    assert info["seed"] == V.SEED and info["release_tag"] == "pilot-2026-hasdeo-123" and info["draw"] == 1
    assert info["not_covered_px"] == SIZE and info["sha256"][V.LGBM_CHANGE] == sha256(lgbm / V.LGBM_CHANGE)

    # never overwritten: the same draw number stops and changes nothing; the next number draws the same sample
    first = (root / "data" / f"{stem}_key.csv").read_bytes()
    again = run(SAMPLER, root, runner, before, lgbm, sheets, 1)
    assert again.returncode != 0 and "already exists" in again.stderr
    assert (root / "data" / f"{stem}_key.csv").read_bytes() == first
    assert run(SAMPLER, root, runner, before, lgbm, sheets, 2).returncode == 0
    second = pd.read_csv(root / "data" / "hasdeo_large_dj2025_dj2026_9b_draw2_key.csv", dtype={"stratum": str})
    assert second.equals(key)

    # scorer dry run with made-up answers: 1a all loss, 1b all not loss, the rest stable forest / non-forest
    ans = sheet.copy()
    forest_t1 = key.stratum.isin(["1a", "1b", "2", "3"])
    forest_t2 = key.stratum.isin(["1b", "2", "3"])
    ans["my_label_t1"] = np.where(forest_t1, "forest", "non-forest")
    ans["my_label_t2"] = np.where(forest_t2, "forest", "non-forest")
    ans["small_clearing"] = ""
    answers = sheets / f"{stem}_to_label_labelled.csv"
    ans.to_csv(answers, index=False)
    scored = run(
        "scripts/evaluate/score_validation_points.py",
        root,
        root / "data" / f"{stem}_key.csv",
        root / "data" / f"{stem}_strata.json",
        answers,
        runner,
        lgbm,
    )
    assert scored.returncode == 0, scored.stderr
    assert "   verdict: supported" in scored.stdout
    assert "User's accuracy" in scored.stdout and "estimated loss" in scored.stdout


def test_sampler_refuses_changed_inputs(tmp_path):
    runner, before, lgbm, sheets, root = synthetic_pilot(tmp_path)
    with rasterio.open(runner / V.RUNNER_FILES["p_after"], "r+") as dst:
        dst.write(np.full((1, SIZE, SIZE), 0.5, "float32"))
    done = run(SAMPLER, root, runner, before, lgbm, sheets, 1)
    assert done.returncode != 0 and "differs from the release" in done.stderr
    assert not any((root / "data").iterdir()) and not sheets.exists()


# --- scoring functions ---
def ref_for(k, n, und=0):
    return [1.0] * k + [0.0] * (n - k) + [np.nan] * und


def test_agreement_test_verdicts():
    def verdict(a, b):
        ref = np.array(ref_for(*a) + ref_for(*b))
        strata = np.array(["1a"] * sum(a[1:]) + ["1b"] * sum(b[1:]))
        return V.agreement_test(ref, strata)

    assert verdict((1, 1), (0, 20))["verdict"] == "not testable this year"  # < 2 decided in 1a
    assert verdict((2, 2), (0, 2))["verdict"] == "not testable this year"  # smallest reachable p = 1/6
    t = verdict((9, 10, 1), (2, 10, 3))
    assert t["verdict"] == "supported" and t["p"] < 0.05 and t["difference"] == pytest.approx(0.7)
    assert t["least_favourable"]["difference"] == pytest.approx(9 / 11 - 5 / 13)
    assert verdict((6, 10), (4, 10))["verdict"] == "consistent, not detected with this sample"
    assert verdict((3, 10), (6, 10))["verdict"] == "does not support"


def test_change_ua_weighting_and_not_estimable():
    ref = np.array(ref_for(8, 10) + ref_for(5, 10, 2))
    strata = np.array(["1a"] * 10 + ["1b"] * 12)
    ua = V.change_ua(ref, strata, {"1a": 100, "1b": 300, "2": 1000})
    assert ua["estimate"] == pytest.approx((100 * 0.8 + 300 * 0.5) / 400)
    assert ua["bounds"]["undecided_loss"] == pytest.approx((100 * 0.8 + 300 * 7 / 12) / 400)
    assert ua["bounds"]["undecided_not_loss"] == pytest.approx((100 * 0.8 + 300 * 5 / 12) / 400)
    ref_one = np.array(ref_for(1, 1, 3) + ref_for(5, 10))
    one = V.change_ua(ref_one, np.array(["1a"] * 4 + ["1b"] * 10), {"1a": 10, "1b": 30})
    assert one["estimate"] is None and set(one["wilson"]) == {"1a", "1b"}
    only_1b = V.change_ua(np.array(ref_for(5, 10)), np.array(["1b"] * 10), {"1a": 0, "1b": 30})
    assert only_1b["estimate"] == pytest.approx(0.5)  # a stratum without pixels takes no part


def test_reference_is_the_phase1_rule():
    table = {
        ("forest", "non-forest", False): 1.0,
        ("forest", "non-forest", True): 0.0,
        ("non-forest", "unsure", False): 0.0,
        ("unsure", "forest", False): 0.0,
        ("forest", "forest", False): 0.0,
    }
    for args, want in table.items():
        assert V.reference(*args) == want
    for args in [("forest", "unsure", False), ("unsure", "non-forest", False), ("unsure", "unsure", False)]:
        assert np.isnan(V.reference(*args))


# --- items and page text ---
def test_items_match_on_the_expected_fields():
    expected = [{"id": "b", "cloud_cover": 1.0}, {"id": "a", "cloud_cover": 2.0}]
    found = [{"id": "a", "cloud_cover": 2.0, "updated": "x"}, {"id": "b", "cloud_cover": 1.0, "updated": "y"}]
    assert V.items_match(found, expected)
    assert not V.items_match(found[:1], expected)
    assert not V.items_match([{**found[0], "cloud_cover": 2.5}, found[1]], expected)
    phase1 = V.pilot_items("dj2025", None)
    assert phase1 and all(set(it) == {"id", "datetime", "cloud_cover", "processing_baseline"} for it in phase1)
    with pytest.raises(ValueError):
        V.pilot_items("dj2024", None)


def test_page_text_is_the_preregistered_sentence():
    prereg = " ".join((REPO / "docs" / "PREREGISTRATION.md").read_text(encoding="utf-8").split())
    assert f'"{V.PAGE_TEXT_AFTER}"' in prereg
    page = (REPO / "scripts" / "evaluate" / "make_labelling_page.py").read_text(encoding="utf-8")
    assert "validation.PAGE_TEXT_AFTER" in page and "validation.items_match" in page


@pytest.mark.skipif(not os.environ.get("MODEL_DIR"), reason="MODEL_DIR not set")
def test_lgbm_change_map_is_the_change_rule_on_lgbm_scores(tmp_path):
    from defmon import change as Ch
    from defmon.predict import lgbm_prob, load_composite, release_models

    runner, before, _, _, root = synthetic_pilot(tmp_path)
    after = runner / V.RUNNER_FILES["after_composite"]
    with rasterio.open(after, "r+") as dst:  # a bare block in the new season
        bands = dst.read()
        bands[:, 50:100, 50:100] = np.array([0.15, 0.2, 0.25, 0.3, 0.35, 0.3], "float32")[:, None, None]
        dst.write(bands)
    # the runner records must describe the changed file
    manifest = json.loads((runner / "run_manifest.json").read_text())
    manifest["files"][after.name]["sha256"] = sha256(after)
    (runner / "run_manifest.json").write_text(json.dumps(manifest))
    sums = {n: f["sha256"] for n, f in manifest["files"].items()} | {
        "run_manifest.json": sha256(runner / "run_manifest.json")
    }
    (runner / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))

    out = tmp_path / "lgbm-new"
    done = run("scripts/evaluate/make_validation_lgbm_change.py", root, runner, before, out)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert len(lines) == 3 and lines[0].startswith("saved ") and re.fullmatch(r"  sha256 [0-9a-f]{64}", lines[1])
    record = json.loads((out / V.LGBM_RECORD).read_text())
    assert record["inputs"][before.name] == sha256(before) and record["inputs"][after.name] == sha256(after)
    assert record["output"] == {V.LGBM_CHANGE: sha256(out / V.LGBM_CHANGE)}

    path = release_models([V.LGBM_MODEL])[V.LGBM_MODEL]["path"]
    b, a = load_composite(before), load_composite(after)
    valid = Ch.valid_pixels(b) & Ch.valid_pixels(a)
    want = Ch.yearly_map(Ch.loss_map(Ch.candidates(lgbm_prob(b, path), lgbm_prob(a, path), valid), Ch.MIN_PX)[0], valid)
    with rasterio.open(out / V.LGBM_CHANGE) as src:
        assert np.array_equal(src.read(1), want)
    assert run("scripts/evaluate/make_validation_lgbm_change.py", root, runner, before, out).returncode != 0
