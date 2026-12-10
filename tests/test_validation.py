"""The Hasdeo validation code on synthetic maps: strata, every path of the draw, spacing per pair, the sampler, the
LightGBM map and the scorer end to end (with made-up answers), the test verdicts and the page's scene check.

The scripts run in this process with a synthetic pilot put in place of the pinned one (validation.PILOT).
"""

import hashlib
import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from scipy.stats import fisher_exact

from defmon import s2_items
from defmon import validation as V
from defmon.predict import FILE_BANDS, HASH_FILE, read_hash_list, sha256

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


# --- the draw on strata arrays ---
def scenario(name):
    """Synthetic strata for each path of the draw."""
    s = base_strata(big3=name in ("both_short", "no_change"))
    if name == "1a_short":  # 120 m 1a square: fewer than 20 points even at 50 m; a long 1b strip
        s[s == C["1a"]] = C["2"]
        s[:12, :12] = C["1a"]
        s[:, 100:150][s[:, 100:150] == C["2"]] = C["1b"]
    elif name == "1b_short":  # small 1b square; a long 1a strip (top-up fits at 100 m)
        s[s == C["1b"]] = C["2"]
        s[150:162, 100:112] = C["1b"]
        s[:, :40][s[:, :40] == C["2"]] = C["1a"]
    elif name == "topup_50m":  # one 500 m 1a square: 20 fit at 100 m, the top-up needs 50 m
        s[(s == C["1a"]) | (s == C["1b"])] = C["2"]
        s[:50, :50] = C["1a"]
        s[150:156, 100:106] = C["1b"]
    elif name == "both_short":
        s[(s == C["1a"]) | (s == C["1b"])] = C["2"]
        s[:6, :6] = C["1a"]
        s[60:66, 60:66] = C["1b"]
    elif name in ("3_does_not_fit", "no_change"):
        s[(s == C["1a"]) | (s == C["1b"])] = C["2"]
    return s


def digest(points):
    return hashlib.sha256(json.dumps(points).encode()).hexdigest()[:16]


# the draw of each scenario with the pre-registered seed, pinned: any change to the order, the rng use, the distances
# or a fallback changes these
GOLDEN = {
    "normal": "5f450090c77602c5",
    "1a_short": "6e34211209fc8514",
    "1b_short": "879e746504747151",
    "topup_50m": "42c8520ca4014212",
    "both_short": "ac2ce37c1332c2b7",
    "3_does_not_fit": "afa1ef290dad9a1b",
}


@pytest.mark.parametrize("name", list(GOLDEN))
def test_golden_draws(name):
    s = scenario(name)
    points, facts = draw(s)
    check_points(points, facts, s)
    assert digest(points) == GOLDEN[name]


def test_normal_draw_follows_the_plan():
    s = scenario("normal")
    points, facts = draw(s)
    assert facts["n_h"] == V.PLAN and facts["fallbacks"] == {}
    assert facts["N_h"]["1a"] == 3 * 1600 and facts["N_h"]["3"] == 2500
    assert draw(s)[0] == points  # same seed, same draw
    order = [h for _, _, h in points]
    assert order != sorted(order)  # shuffled


def test_1a_short_gives_its_points_to_1b_after_the_50m_attempt():
    s = scenario("1a_short")
    points, facts = draw(s)
    n = facts["n_h"]
    assert facts["fallbacks"]["1a"].startswith("50 m") and facts["distance_m"]["1a"] == 50
    assert n["1a"] < 20 and n["1b"] == 40 - n["1a"]
    assert n["2"] == 15 and n["3"] == 15 and n["4"] == 10
    # the 50 m attempt was used
    xy = np.array([[c, r] for r, c, h in points if h == "1a"]) * 10.0
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    d[np.diag_indices(len(xy))] = np.inf
    assert d.min() < 100  # some 1a pairs use the 50 m fallback


def test_1b_short_tops_up_1a_and_keeps_the_first_points():
    s = scenario("1b_short")
    points, facts = draw(s)
    n = facts["n_h"]
    assert n["1b"] < 20 and n["1a"] == 40 - n["1b"] and "at 100 m" in facts["fallbacks"]["1a_topup"]
    assert "1a" not in facts["fallbacks"] and facts["distance_m"]["1a"] == 100
    # the first 20 1a points of the draw stay: the same draw without the top-up gives them
    s_no_topup = s.copy()
    s_no_topup[s == C["1b"]] = C["2"]
    s_no_topup[0:200, 200:280] = C["1b"]  # enough 1b, far from 1a: no top-up
    first, facts2 = draw(s_no_topup)
    assert "1a_topup" not in facts2["fallbacks"]
    first_1a = {(r, c) for r, c, h in first if h == "1a"}
    assert first_1a <= {(r, c) for r, c, h in points if h == "1a"}


def test_topup_retries_at_50m():
    s = scenario("topup_50m")
    points, facts = draw(s)
    assert "1a" not in facts["fallbacks"]  # first pass at 100 m
    assert "at 50 m" in facts["fallbacks"]["1a_topup"] and facts["distance_m"]["1a"] == 50
    assert "1a_topup_100m" in facts["skipped_by_distance"] and "1a_topup_50m" in facts["skipped_by_distance"]


def test_both_short_share_the_rest_to_2_3_4():
    points, facts = draw(scenario("both_short"))
    n = facts["n_h"]
    rest = 40 - n["1a"] - n["1b"]
    assert n["2"] - 15 == rest // 3 + (rest % 3 > 0) and n["4"] - 10 == rest // 3
    assert n["3"] - 15 == rest // 3 + (rest % 3 > 1)


@pytest.mark.parametrize("px, merged", [(1600, True), (1999, True), (2000, False)])
def test_small_possible_loss_is_merged_before_the_draw(px, merged):
    s = base_strata()
    s[s == C["3"]] = C["4"]
    s[:50, 160:210] = C["3"]
    s[:50, 160:210].flat[px:] = C["4"]
    assert (s == C["3"]).sum() == px
    points, facts = draw(s)
    check_points(points, facts, s)
    assert ("3" not in facts["n_h"]) == merged
    if merged:
        assert facts["n_h"]["4"] == 25 and "< 2000 px" in facts["fallbacks"]["3"]
        assert facts["N_h"]["4"] == int(((s == C["4"]) | (s == C["3"])).sum())


def test_possible_loss_that_cannot_take_its_points_is_merged():
    points, facts = draw(scenario("3_does_not_fit"))  # no change: 3 must take 15 + 13 points in a 500 m square
    assert facts["fallbacks"]["change"] == "no change mapped"
    assert "3" not in facts["n_h"] and "did not fit" in facts["fallbacks"]["3"]
    assert facts["n_h"] == {"1a": 0, "1b": 0, "2": 29, "4": 51}


def test_no_change_split():
    s = scenario("no_change")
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


@pytest.mark.parametrize("short", ["2", "4"])
def test_stop_when_stable_forest_or_other_is_too_small(short):
    s = base_strata()
    other = "4" if short == "2" else "2"
    s[s == C[short]] = C[other]
    s[150:155, 60:65] = C[short]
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


# --- the scripts on a synthetic pilot ---
def write(path, data, nodata=None, bands=None):
    count = 1 if data.ndim == 2 else data.shape[0]
    profile = {"driver": "GTiff", "height": SIZE, "width": SIZE, "count": count, "dtype": data.dtype}
    with rasterio.open(path, "w", crs="EPSG:32644", transform=TF, nodata=nodata, **profile) as dst:
        dst.write(data if data.ndim == 3 else data[None])
        if bands:
            dst.descriptions = tuple(bands)


ITEMS_AFTER = [
    {
        "id": "S2_A",
        "datetime": "2025-12-05T05:12:33Z",
        "cloud_cover": 1.5,
        "processing_baseline": "05.11",
        "updated": "u1",
    },
    {
        "id": "S2_B",
        "datetime": "2025-12-10T05:12:33Z",
        "cloud_cover": 3.0,
        "processing_baseline": "05.11",
        "updated": "u2",
    },
]


def write_runner_records(runner, manifest):
    (runner / "run_manifest.json").write_text(json.dumps(manifest))
    sums = {n: f["sha256"] for n, f in manifest["files"].items()}
    sums["run_manifest.json"] = sha256(runner / "run_manifest.json")
    (runner / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    """A synthetic pilot (runner files, before composite, LightGBM map and record) put in place of the pinned one."""
    u, lg, pb, pa, valid = maps()
    runner, lgbm, sheets, root = (tmp_path / n for n in ["runner", "lgbm", "sheets", "root"])
    for f in (runner, lgbm, root / "data", root / "outputs"):
        f.mkdir(parents=True)
    comp = np.full((6, SIZE, SIZE), 0.2, "float32")
    comp[:, ~valid] = np.nan
    before = tmp_path / "before_composite.tif"
    after_name = V.RUNNER_FILES["after_composite"]
    write(before, comp, bands=FILE_BANDS)
    write(runner / after_name, comp, bands=FILE_BANDS)
    write(runner / V.RUNNER_FILES["change"], u, nodata=255)
    write(runner / V.RUNNER_FILES["p_before"], pb)
    write(runner / V.RUNNER_FILES["p_after"], pa)
    write(lgbm / V.LGBM_CHANGE, lg, nodata=255)
    (tmp_path / "v1.sha256").write_text(f"{sha256(before)}  {before.name}\n")
    manifest = {
        "aoi": V.AOI,
        "release_tag": "pilot-2026-hasdeo-123",
        "github_run": {"GITHUB_RUN_ID": "123"},
        "before": {"season": "dj2025", "source": {"file": before.name, "sha256": sha256(before)}},
        "after": {"season": "dj2026", "estimate": {"items": ITEMS_AFTER}},
        "code": {"commit": "abc", "dirty": False},
        "gate": "PASS",
        "files": {n: {"sha256": sha256(runner / n)} for n in V.RUNNER_FILES.values()},
    }
    write_runner_records(runner, manifest)
    record = {
        "release_tag": "pilot-2026-hasdeo-123",
        "inputs": {
            before.name: sha256(before),
            after_name: manifest["files"][after_name]["sha256"],
            "lgbm_all_v2.txt": read_hash_list(HASH_FILE)["lgbm_all_v2.txt"],
        },
        "lightgbm_version": "test",
        "rule": [0.75, 0.25, 100],
        "mask": "all 6 bands valid in both composites",
        "output": {V.LGBM_CHANGE: sha256(lgbm / V.LGBM_CHANGE)},
    }
    (lgbm / V.LGBM_RECORD).write_text(json.dumps(record))
    fake = {"tag": "pilot-2026-hasdeo-123", "commit": "abc", "before_file": before.name}
    monkeypatch.setattr(V, "PILOT", fake | {"before_hashes": tmp_path / "v1.sha256"})
    return SimpleNamespace(runner=runner, before=before, lgbm=lgbm, sheets=sheets, root=root, manifest=manifest)


def script(name, monkeypatch, root):
    """Load scripts/evaluate/<name>.py as a module with ROOT = root."""
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "evaluate" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", root, raising=False)
    return module


STEM = "hasdeo_large_dj2025_dj2026_9b_draw1"


def test_sampler_and_scorer_end_to_end(pilot, monkeypatch, capsys):
    p = pilot
    sampler = script("sample_validation_points", monkeypatch, p.root)
    sampler.main(p.runner, p.before, p.lgbm, p.sheets, "1")
    out = capsys.readouterr()
    # stdout: the fixed plan, the seed, two checksums and paths, nothing computed from the maps
    lines = out.out.splitlines()
    assert lines[0] == "80 points (planned 1a 20 / 1b 20 / 2 15 / 3 15 / 4 10), seed 20261210"
    assert re.fullmatch(r"  U-Net change map sha256 [0-9a-f]{64}", lines[1])
    assert re.fullmatch(r"  LightGBM change map sha256 [0-9a-f]{64}", lines[2])
    assert lines[3].startswith("  key + strata") and lines[4].startswith("  blind sheet: ") and len(lines) == 5
    assert out.err == ""

    key = pd.read_csv(p.root / "data" / f"{STEM}_key.csv", dtype={"stratum": str})
    sheet = pd.read_csv(p.sheets / f"{STEM}_to_label.csv")
    info = json.loads((p.root / "data" / f"{STEM}_strata.json").read_text())
    assert sheet.columns.tolist() == ["point_id", "lat", "lon", "my_label_t1", "my_label_t2", "small_clearing"]
    assert sheet.point_id.tolist() == key.point_id.tolist() == list(range(1, 81))
    assert info["seed"] == V.SEED and info["release_tag"] == "pilot-2026-hasdeo-123" and info["draw"] == 1
    assert info["not_covered_px"] == SIZE and info["sha256"][V.LGBM_CHANGE] == sha256(p.lgbm / V.LGBM_CHANGE)

    # never overwritten: the same draw number stops and changes nothing; the next number draws the same sample
    first = (p.root / "data" / f"{STEM}_key.csv").read_bytes()
    with pytest.raises(SystemExit, match="already exists"):
        sampler.main(p.runner, p.before, p.lgbm, p.sheets, "1")
    assert (p.root / "data" / f"{STEM}_key.csv").read_bytes() == first
    sampler.main(p.runner, p.before, p.lgbm, p.sheets, "2")
    second = pd.read_csv(p.root / "data" / "hasdeo_large_dj2025_dj2026_9b_draw2_key.csv", dtype={"stratum": str})
    assert second.equals(key)

    # scorer dry runs with made-up answers (a separate process, as it will run)
    def score(t1, t2, name):
        ans = sheet.copy()
        ans["my_label_t1"], ans["my_label_t2"], ans["small_clearing"] = t1, t2, ""
        answers = p.sheets / name
        ans.to_csv(answers, index=False)
        args = [p.root / "data" / f"{STEM}_key.csv", p.root / "data" / f"{STEM}_strata.json", answers, p.runner, p.lgbm]
        env = {**os.environ, "DEFMON_ROOT": str(p.root), "PYTHONPATH": str(REPO / "src")}
        script_path = REPO / "scripts" / "evaluate" / "score_validation_points.py"
        done = subprocess.run(
            [sys.executable, str(script_path), *map(str, args)], env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        again = subprocess.run(
            [sys.executable, str(script_path), *map(str, args)], env=env, capture_output=True, text=True
        )
        assert again.returncode != 0 and "already exists" in again.stderr  # the real scoring runs once
        (p.root / "outputs" / f"{STEM}_scored.csv").unlink()
        return done.stdout

    s = key.stratum
    # 1a all loss, 1b all not loss, the rest stable forest / non-forest
    t1 = np.where(s.isin(["1a", "1b", "2", "3"]), "forest", "non-forest")
    got = score(t1, np.where(s.isin(["1b", "2", "3"]), "forest", "non-forest"), "a.csv")
    assert "   verdict: supported" in got and "User's accuracy" in got and "estimated loss" in got
    # every 1a answer unsure: not testable, user's accuracy and area not estimable
    got = score(np.where(s == "1a", "unsure", t1), np.where(s.isin(["1b", "2", "3"]), "forest", "non-forest"), "b.csv")
    assert "verdict: not testable this year" in got and "not estimable (1a or 1b" in got
    assert "not estimable: stratum 1a" in got and not re.search(r"[ (]-0\.0", got)


def test_sampler_records_unknown_commit_without_git(pilot, monkeypatch, capsys):
    p = pilot
    sampler = script("sample_validation_points", monkeypatch, p.root)

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(sampler.subprocess, "run", no_git)
    sampler.main(p.runner, p.before, p.lgbm, p.sheets, "1")
    info = json.loads((p.root / "data" / f"{STEM}_strata.json").read_text())
    assert info["sampler_commit"] == "unknown" and info["sampler_dirty"] is None


def test_sampler_refuses_changed_inputs(pilot, monkeypatch):
    p = pilot
    sampler = script("sample_validation_points", monkeypatch, p.root)
    with rasterio.open(p.runner / V.RUNNER_FILES["p_after"], "r+") as dst:
        dst.write(np.full((1, SIZE, SIZE), 0.5, "float32"))
    with pytest.raises(ValueError, match="differs from the release"):
        sampler.main(p.runner, p.before, p.lgbm, p.sheets, "1")
    assert not any((p.root / "data").iterdir()) and not p.sheets.exists()


@pytest.mark.parametrize("field", ["tag", "commit", "before_file", "before_hash"])
def test_only_the_pinned_pilot_is_accepted(pilot, monkeypatch, tmp_path, field):
    if field == "before_hash":  # the released list holds another hash for the before file
        other = tmp_path / "other.sha256"
        other.write_text(f"{'0' * 64}  {V.PILOT['before_file']}\n")
        monkeypatch.setattr(V, "PILOT", V.PILOT | {"before_hashes": other})
    else:
        monkeypatch.setattr(V, "PILOT", V.PILOT | {field: "other"})
    with pytest.raises(ValueError, match="pinned pilot|released one"):
        V.check_runner(pilot.runner)


@pytest.mark.parametrize("change", ["rule", "mask", "model"])
def test_sampler_refuses_a_lgbm_record_of_other_inputs(pilot, monkeypatch, change):
    p = pilot
    record = json.loads((p.lgbm / V.LGBM_RECORD).read_text())
    if change == "rule":
        record["rule"] = [0.75, 0.25, 50]
    elif change == "mask":
        record["mask"] = "no mask"
    else:
        record["inputs"]["lgbm_all_v2.txt"] = "0" * 64
    (p.lgbm / V.LGBM_RECORD).write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="not made from these inputs"):
        script("sample_validation_points", monkeypatch, p.root).main(p.runner, p.before, p.lgbm, p.sheets, "1")


@pytest.mark.skipif(not os.environ.get("MODEL_DIR"), reason="MODEL_DIR not set")
def test_lgbm_change_map_is_the_change_rule_on_lgbm_scores(pilot, monkeypatch, capsys, tmp_path):
    from defmon import change as Ch
    from defmon.predict import lgbm_prob, load_composite, release_models

    p = pilot
    after = p.runner / V.RUNNER_FILES["after_composite"]
    with rasterio.open(after, "r+") as dst:  # a bare block in the new season
        bands = dst.read()
        bands[:, 50:100, 50:100] = np.array([0.15, 0.2, 0.25, 0.3, 0.35, 0.3], "float32")[:, None, None]
        dst.write(bands)
    p.manifest["files"][after.name]["sha256"] = sha256(after)
    write_runner_records(p.runner, p.manifest)

    out = tmp_path / "lgbm-new"
    module = script("make_validation_lgbm_change", monkeypatch, p.root)
    module.main(p.runner, p.before, out)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and lines[0].startswith("saved ") and re.fullmatch(r"  sha256 [0-9a-f]{64}", lines[1])
    record = json.loads((out / V.LGBM_RECORD).read_text())
    assert record["inputs"][p.before.name] == sha256(p.before) and record["inputs"][after.name] == sha256(after)
    assert record["output"] == {V.LGBM_CHANGE: sha256(out / V.LGBM_CHANGE)}

    path = release_models([V.LGBM_MODEL])[V.LGBM_MODEL]["path"]
    b, a = load_composite(p.before), load_composite(after)
    valid = Ch.valid_pixels(b) & Ch.valid_pixels(a)
    want = Ch.yearly_map(Ch.loss_map(Ch.candidates(lgbm_prob(b, path), lgbm_prob(a, path), valid), Ch.MIN_PX)[0], valid)
    with rasterio.open(out / V.LGBM_CHANGE) as src:
        assert np.array_equal(src.read(1), want)
    with pytest.raises(SystemExit, match="already exists"):
        module.main(p.runner, p.before, out)


# --- the page's scene check (no chip is read when it fails) ---
def fake_items(records):
    return [
        SimpleNamespace(
            id=r["id"],
            datetime=r["datetime"],
            geometry={
                "type": "Polygon",
                "coordinates": [[[82.6, 22.6], [83.0, 22.6], [83.0, 23.0], [82.6, 23.0], [82.6, 22.6]]],
            },
            assets={"visual": SimpleNamespace(href="not-read")},
            properties={
                "datetime": r["datetime"],
                "eo:cloud_cover": r["cloud_cover"],
                "s2:processing_baseline": r["processing_baseline"],
                "updated": r.get("updated", "later"),
            },
        )
        for r in records
    ]


def page_run(monkeypatch, sheet, runner):
    from defmon import bytecount

    monkeypatch.setattr(bytecount, "start", lambda: bytecount.ByteCounter())  # no handler left on the rasterio logger
    page = REPO / "scripts" / "evaluate" / "make_labelling_page.py"
    args = ["points", str(sheet), "hasdeo_large", "both", "dj2025", "dj2026", str(runner)]
    monkeypatch.setattr(sys, "argv", [str(page), *args])
    runpy.run_path(str(page), run_name="__main__")


def test_page_refuses_another_pilot(pilot, monkeypatch, tmp_path, no_network):
    sheet = tmp_path / "sheet.csv"
    pd.DataFrame({"point_id": [1], "lat": [22.8], "lon": [82.8]}).to_csv(sheet, index=False)

    def no_search(*args):
        raise AssertionError("scene search")

    monkeypatch.setattr(s2_items, "full_cover_items", no_search)
    monkeypatch.setattr(V, "PILOT", V.PILOT | {"tag": "pilot-2026-hasdeo-999"})
    with pytest.raises(ValueError, match="pinned pilot"):
        page_run(monkeypatch, sheet, pilot.runner)


@pytest.mark.parametrize("same", [True, False])
def test_page_checks_the_scenes_before_any_chip(pilot, monkeypatch, tmp_path, same, no_network):
    sheet = tmp_path / "sheet.csv"
    pd.DataFrame({"point_id": [1], "lat": [22.8], "lon": [82.8]}).to_csv(sheet, index=False)
    after = ITEMS_AFTER if same else ITEMS_AFTER[:1]
    by_season = {"2024-12-01": V.pilot_items("dj2025", None), "2025-12-01": after}
    monkeypatch.setattr(s2_items, "full_cover_items", lambda aoi, dates: fake_items(by_season[dates[0]]))

    def no_chip(*args, **kwargs):
        raise AssertionError("chip read")

    monkeypatch.setattr(rasterio, "open", no_chip)
    if same:
        with pytest.raises(AssertionError, match="chip read"):  # the check passed, chips come next
            page_run(monkeypatch, sheet, pilot.runner)
    else:
        with pytest.raises(SystemExit, match="items of dj2026 differ"):
            page_run(monkeypatch, sheet, pilot.runner)


# --- scoring functions ---
def ref_for(k, n, und=0):
    return [1.0] * k + [0.0] * (n - k) + [np.nan] * und


def verdict(a, b):
    ref = np.array(ref_for(*a) + ref_for(*b))
    strata = np.array(["1a"] * sum(a[1:]) + ["1b"] * sum(b[1:]))
    return V.agreement_test(ref, strata)


def test_agreement_test_verdicts():
    assert verdict((1, 1), (0, 20))["verdict"] == "not testable this year"  # < 2 decided in 1a
    assert verdict((2, 2), (0, 2))["verdict"] == "not testable this year"  # smallest reachable p = 1/6
    t = verdict((9, 10, 1), (2, 10, 3))
    assert t["verdict"] == "supported" and t["p"] < 0.05 and t["difference"] == pytest.approx(0.7)
    assert t["p"] == pytest.approx(fisher_exact([[9, 1], [2, 8]], alternative="greater")[1])
    # least favourable: 1a undecided as not loss, 1b undecided as loss
    assert t["least_favourable"]["difference"] == pytest.approx(9 / 11 - 5 / 13)
    assert t["least_favourable"]["p"] == pytest.approx(fisher_exact([[9, 2], [5, 8]], alternative="greater")[1])
    assert verdict((6, 10), (4, 10))["verdict"] == "consistent, not detected with this sample"
    assert verdict((3, 10), (6, 10))["verdict"] == "does not support"
    assert "least_favourable" not in verdict((1, 1, 2), (0, 20))  # only when the test runs


def test_agreement_test_is_one_sided():
    # 4/4 vs 0/4: one-sided p = 1/70; two-sided would be 2/70
    t = verdict((4, 4), (0, 4))
    assert t["smallest_reachable_p"] == pytest.approx(1 / 70) and t["verdict"] == "supported"
    assert t["p"] == pytest.approx(1 / 70)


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
