"""models/registry.json against the committed files it repeats. No network (the releases: scripts/check_registry.py)."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from defmon.predict import read_hash_list

REPO = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("check_registry", REPO / "scripts" / "check_registry.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cr = load_script()
REG = cr.load()
MODELS = {m["id"]: m for m in REG["models"]}
MAPS = {m["id"]: m for m in REG["maps"]}
V2 = MODELS["models-v2"]
HEX = re.compile(r"[0-9a-f]{32}|[0-9a-f]{40}|[0-9a-f]{64}")


def text(path):
    return (REPO / path).read_text(encoding="utf-8")


def flat(s):
    return re.sub(r"\s+", " ", s)


def strings(node):
    """Every string value in the registry, hashes left out."""
    if isinstance(node, dict):
        return [s for v in node.values() for s in strings(v)]
    if isinstance(node, list):
        return [s for v in node for s in strings(v)]
    return [HEX.sub("", node)] if isinstance(node, str) else []


def test_released_files_are_those_of_the_hash_lists():
    assert {f["name"]: f["sha256"] for f in V2["files"]} == read_hash_list(REPO / V2["release"]["hash_list"])
    composites = read_hash_list(REPO / "models" / "composites-v1.sha256")
    for d in V2["training"]["data"]:
        assert d["release"] == "composites-v1" and composites[d["file"]] == d["sha256"]


def test_md5_values_are_those_of_the_training_manifest():
    manifest = json.loads(text(V2["training"]["manifest"]))
    data = {Path(k).name: v for k, v in manifest["data_files_md5"].items()}
    files = {Path(k).name: v for k, v in manifest["model_files_md5"].items()}
    for f in V2["files"]:
        if "md5" in f:
            assert files[f["name"]] == f["md5"], f["name"]
    assert {f["name"] for f in V2["files"] if "md5" in f} == {n for n in files if n.endswith((".pt", ".txt"))}
    for d in V2["training"]["data"] + V2["training"]["labels"]["files"]:
        assert data[d["file"]] == d["md5"], d["file"]
    assert (
        V2["training"]["labels"]["rule"] == "labels.current in docs/manifest_hasdeo_large.json" and manifest["labels"]
    )


def test_scored_maps_are_those_of_the_sample_files():
    for mp in REG["maps"]:
        recorded = text(mp["recorded_in"])
        if mp["sha256"] is None:
            assert "no hash" in mp["note"].lower() and all(n.strip() in recorded for n in mp["file"].split(","))
            continue
        strata = json.loads(recorded)
        hashes = strata.get("sha256", {})
        assert hashes.get(mp["file"]) == mp["sha256"] or (
            Path(strata["map"].replace("\\", "/")).name == mp["file"] and strata["map_sha256"] == mp["sha256"]
        ), mp["id"]
    yearly = json.loads(text(MAPS["hasdeo-yearly-2026"]["recorded_in"]))
    assert yearly["release_tag"] in MAPS["hasdeo-yearly-2026"]["releases"]
    assert yearly["sha256"]["lgbm_all_v2.txt"] == next(
        f["sha256"] for f in V2["files"] if f["name"] == "lgbm_all_v2.txt"
    )


def test_every_result_row_has_exactly_one_entry():
    rows = [(t, first) for t, first, _ in cr.results_rows(text("docs/RESULTS.md"))]
    assert len(rows) == len(set(rows)) == 14
    assert sorted((r["table"], r["row"]) for r in REG["results"]) == sorted(rows)
    for r in REG["results"]:
        assert set(r["models"]) <= set(MODELS) and set(r["maps"]) <= set(MAPS), r["row"]
        for mid in r["maps"]:
            assert set(MAPS[mid]["models"]) <= set(r["models"]), (r["row"], mid)


def test_named_files_exist_and_quotes_are_found():
    for m in REG["models"]:
        for path in m.get("scripts", []) + m.get("training", {}).get("code", {}).get("public", {}).get("files", []):
            assert (REPO / path).is_file(), path
        for e in m["evidence"]:
            assert flat(e["quote"]) in flat(text(e["file"])), (m["id"], e["quote"])
    for path in [V2["release"]["model_card"], V2["training"]["labels"]["script"], V2["training"]["manifest"]]:
        assert (REPO / path).is_file(), path
    assert V2["training"]["environment"]["file"] in {f["name"] for f in V2["files"]}


def test_status_words():
    words = set(REG["status_words"])
    for m in REG["models"] + REG["maps"]:
        assert m["status"] in words, m["id"]
    for m in REG["models"]:
        assert (m["status"] == "superseded") == (m["superseded_by"] is not None), m["id"]
        assert (m["status"] == "not released") == ("release" not in m), m["id"]
    for mp in REG["maps"]:
        assert (mp["status"] == "released") == bool(mp["releases"]), mp["id"]
        assert set(mp["models"]) <= set(MODELS)


def test_private_commits_say_they_cannot_be_checked():
    for a in V2["training"]["code"]["as_run"]:
        assert re.fullmatch(r"[0-9a-f]{40}", a["commit"]) and "cannot be checked from outside" in a["note"]


def test_no_result_number_and_no_banned_word():
    results = text("docs/RESULTS.md")
    numbers = {n for _, _, cells in cr.results_rows(results) for c in cells[1:2] for n in re.findall(r"\d+\.\d+", c)}
    words = " ".join(strings(REG)).lower().replace("cc by 4.0", "")  # a licence name, not a result
    assert numbers and not [n for n in numbers if n in words]
    words = re.sub(r"unet_deployed|fit_deployed_baselines", "", words)  # code and file names keep their wording
    banned = ["deployed", "validated", "ground truth", "real-time", "monitoring system", "outperforms ndvi"]
    assert not [w for w in banned if w in words]


def test_the_page_is_made_from_the_registry():
    written = (REPO / "models" / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert written == cr.page(REG), "run: python scripts/check_registry.py --write"
    assert "huggingface.co/smp-hub" in written and "hf.co/" not in written


@pytest.mark.parametrize(
    "change, test",
    [
        ("hash", test_released_files_are_those_of_the_hash_lists),
        ("md5", test_md5_values_are_those_of_the_training_manifest),
        ("row", test_every_result_row_has_exactly_one_entry),
        ("tag", test_scored_maps_are_those_of_the_sample_files),
        ("status", test_status_words),
        ("number", test_no_result_number_and_no_banned_word),
    ],
)
def test_a_changed_registry_fails(change, test, monkeypatch):
    """The tests above, run on a registry with one value changed, must fail."""
    reg = json.loads(json.dumps(REG))
    v2 = reg["models"][0]
    flip = lambda h: ("0" if h[0] != "0" else "1") + h[1:]  # noqa: E731
    if change == "hash":
        v2["files"][0]["sha256"] = flip(v2["files"][0]["sha256"])
    elif change == "md5":
        v2["training"]["labels"]["files"][0]["md5"] = flip(v2["training"]["labels"]["files"][0]["md5"])
    elif change == "row":
        reg["results"][0]["row"] += " "
    elif change == "tag":
        reg["maps"][0]["releases"] = ["audit-2026-x"]
    elif change == "status":
        v2["status"] = "superseded"
    else:
        reg["maps"][0]["what"] += " (77.0)"
    for name, value in {"REG": reg, "V2": v2, "MAPS": {m["id"]: m for m in reg["maps"]}}.items():
        monkeypatch.setitem(globals(), name, value)
    monkeypatch.setitem(globals(), "MODELS", {m["id"]: m for m in reg["models"]})
    with pytest.raises(AssertionError):
        test()


# The online check, with the releases faked.


def fake_releases(monkeypatch, change=None):
    answers = {}
    sums = "".join(f"{f['sha256']}  {f['name']}\n" for f in V2["files"])
    answers[f"{cr.DOWNLOAD}/models-v2/SHA256SUMS"] = sums
    answers[f"{cr.DOWNLOAD}/composites-v1/SHA256SUMS"] = "".join(
        f"{d['sha256']}  {d['file']}\n" for d in V2["training"]["data"]
    )
    for mp in REG["maps"]:
        for tag in mp["releases"]:
            answers[f"{cr.DOWNLOAD}/{tag}/SHA256SUMS"] = f"{mp['sha256']}  {mp['file']}\n"
        if "run" in mp:
            run = mp["run"]
            files = {f["name"]: f["sha256"] for f in V2["files"] if f["name"].startswith(("unet", "model_stats"))}
            manifest = {"code": {"commit": run["commit"]}, "image": run["image"]}
            manifest["models"] = {"release": "models-v2", "files_sha256": files}
            answers[f"{cr.DOWNLOAD}/{run['release']}/run_manifest.json"] = json.dumps(manifest)
            answers[cr.TAG_REF + run["release"]] = json.dumps({"object": {"type": "commit", "sha": run["commit"]}})
    answers[cr.TAG_REF + "models-v2"] = json.dumps({"object": {"type": "commit", "sha": V2["release"]["commit"]}})
    if change:
        answers[change[0]] = change[1]
    asked = []

    def get(url):
        asked.append(url)
        return answers[url].encode()

    monkeypatch.setattr(cr, "get", get)
    return asked


def test_the_online_check_passes_on_matching_releases_and_reads_fixed_tags_only(monkeypatch):
    asked = fake_releases(monkeypatch)
    assert cr.check_online(REG) == []
    assert not [u for u in asked if u.endswith("/releases") or "releases?" in u or "2027" in u]


def test_the_online_check_finds_a_changed_file_and_a_moved_tag(monkeypatch):
    fake_releases(monkeypatch, (f"{cr.DOWNLOAD}/models-v2/SHA256SUMS", "0" * 64 + "  unet_all_seed0_v2.pt\n"))
    assert "models-v2: SHA256SUMS differs from the registry" in cr.check_online(REG)
    fake_releases(monkeypatch, (cr.TAG_REF + "models-v2", json.dumps({"object": {"type": "commit", "sha": "1" * 40}})))
    assert cr.check_online(REG) == [f"models-v2: the tag points at {'1' * 40}, not {V2['release']['commit']}"]


def test_downloaded_files_are_checked_by_md5_and_sha256(tmp_path):
    files = [("models-v2", f["name"]) for f in V2["files"]] + [
        (d["release"], d["file"]) for d in V2["training"]["data"]
    ]
    for tag, name in files:
        (tmp_path / tag).mkdir(exist_ok=True)
        (tmp_path / tag / name).write_bytes(b"not the release file")
    assert len(cr.check_downloads(REG, tmp_path)) == len(files)
    (tmp_path / "models-v2" / V2["files"][0]["name"]).unlink()
    with pytest.raises(FileNotFoundError):
        cr.check_downloads(REG, tmp_path)
