"""Choice and hash check of the before composite, including the fallback after an insufficient-data year."""

import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import pytest

from defmon import annual, seasons
from defmon import predict as P

REPO = Path(__file__).resolve().parents[1]
AOI = "hasdeo_large"


def load_script(rel_path):
    spec = importlib.util.spec_from_file_location(Path(rel_path).stem, REPO / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest(season, gate="PASS", digest="a" * 64, aoi=AOI):
    files = {f"{aoi}_{season}_composite.tif": {"sha256": digest}} if gate == "PASS" else {}
    return {"aoi": aoi, "after": {"season": season}, "gate": gate, "files": files}


@pytest.fixture
def gb(tmp_path, monkeypatch, no_network):
    """The script with the releases replaced by a dict {tag: run_manifest}; a tag not in it is a 404."""
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    module = load_script("scripts/data/get_before_composite.py")
    module.releases, module.asked = {}, []

    def release_manifest(tag):
        module.asked.append(tag)
        return module.releases.get(tag)

    monkeypatch.setattr(module, "release_manifest", release_manifest)
    return module


def test_first_yearly_run_uses_the_phase1_composite(gb):
    want = P.read_hash_list(seasons.COMPOSITES_V1)["hasdeo_large_t2_composite.tif"]
    assert gb.choose(AOI, "dj2026") == ("dj2025", "composites-v1", "hasdeo_large_t2_composite.tif", want, [])
    assert gb.choose("singrauli", "dj2026")[2] == "singrauli_t2_composite.tif"
    assert gb.asked == []  # no release read


def test_each_region_walks_its_own_tags(gb):
    gb.releases["audit-2026-hasdeo"] = manifest("dj2026")
    gb.releases["audit-2026-singrauli"] = manifest("dj2026", digest="c" * 64, aoi="singrauli")
    assert gb.choose("singrauli", "dj2027")[1:4] == ("audit-2026-singrauli", "singrauli_dj2026_composite.tif", "c" * 64)
    assert gb.asked == ["audit-2026-singrauli", "audit-2026-singrauli-r2"]


def test_latest_rerun_of_a_pass_year(gb):
    gb.releases["audit-2027-hasdeo"] = manifest("dj2027", digest="a" * 64)
    gb.releases["audit-2027-hasdeo-r2"] = manifest("dj2027", digest="b" * 64)
    season, tag, name, digest, skipped = gb.choose(AOI, "dj2028")
    assert (season, tag, name, digest) == (
        "dj2027",
        "audit-2027-hasdeo-r2",
        f"{AOI}_dj2027_composite.tif",
        "b" * 64,
    )
    assert skipped == []
    assert gb.asked == ["audit-2027-hasdeo", "audit-2027-hasdeo-r2", "audit-2027-hasdeo-r3"]


def test_insufficient_years_are_skipped(gb):
    gb.releases["audit-2027-hasdeo"] = manifest("dj2027", gate="INSUFFICIENT_DATA")
    gb.releases["audit-2026-hasdeo"] = manifest("dj2026")
    assert gb.choose(AOI, "dj2028")[:2] == ("dj2026", "audit-2026-hasdeo")  # a 2-year interval
    gb.releases["audit-2026-hasdeo"] = manifest("dj2026", gate="INSUFFICIENT_DATA")
    assert gb.choose(AOI, "dj2028")[:2] == ("dj2025", "composites-v1")  # 3 years, back to Phase 1
    assert gb.choose(AOI, "dj2028")[4] == [
        {"season": "dj2027", "tag": "audit-2027-hasdeo"},
        {"season": "dj2026", "tag": "audit-2026-hasdeo"},
    ]
    gb.releases["audit-2026-hasdeo-r2"] = manifest("dj2026")  # a later re-run of 2026 passed
    assert gb.choose(AOI, "dj2028")[:2] == ("dj2026", "audit-2026-hasdeo-r2")


@pytest.mark.parametrize(
    "release, message",
    [
        (None, "no release audit-2027-hasdeo"),
        (manifest("dj2027", aoi="singrauli"), "not for hasdeo_large dj2027"),
        (manifest("dj2026"), "not for hasdeo_large dj2027"),
        (manifest("dj2027", gate="ERROR"), "not a PASS release"),
        (manifest("dj2027", gate="NOT_CHECKED"), "not a PASS release"),
        ({**manifest("dj2027"), "files": {}}, "not a PASS release"),
    ],
)
def test_anything_else_stops(gb, release, message):
    if release is not None:
        gb.releases["audit-2027-hasdeo"] = release
    with pytest.raises(SystemExit, match=message):
        gb.choose(AOI, "dj2028")


def test_no_published_composite_before_the_yearly_releases(gb):
    with pytest.raises(SystemExit, match="no published composite"):
        gb.choose("singrauli", "dj2025")  # dj2024: no Phase 1 composite, no yearly release


def test_only_a_404_means_no_release(monkeypatch, no_network):
    module = load_script("scripts/data/get_before_composite.py")

    def answer(code):
        def urlopen(url, timeout):
            raise urllib.error.HTTPError(url, code, "test", {}, io.BytesIO())

        return urlopen

    monkeypatch.setattr(module.urllib.request, "urlopen", answer(404))
    assert module.release_manifest("audit-2027-hasdeo") is None
    for code in [403, 500]:
        monkeypatch.setattr(module.urllib.request, "urlopen", answer(code))
        with pytest.raises(urllib.error.HTTPError):
            module.release_manifest("audit-2027-hasdeo")


def pass_item_check(folder):
    (folder / "estimate.json").write_text("{}")
    (folder / "gate.json").write_text(json.dumps({"status": "ITEMS_OK"}))
    annual.write_record(
        folder / "gate_stage.json", {"estimate.json": folder / "estimate.json"}, {}, [folder / "gate.json"]
    )


def test_download_needs_the_choice_and_the_item_check(gb):
    folder = annual.work_dir(AOI, "dj2028")
    comp = folder / "inputs" / f"{AOI}_dj2027_composite.tif"
    comp.parent.mkdir()
    comp.write_bytes(b"composite bytes")
    gb.releases["audit-2027-hasdeo"] = manifest("dj2027", digest=P.sha256(comp))
    with pytest.raises(SystemExit, match="choose-only first"):
        gb.main(AOI, "dj2028")
    gb.main(AOI, "dj2028", choose_only=True)
    assert json.loads((folder / "pair.json").read_text())["before"] == "dj2027"
    assert json.loads((folder / "before_choice.json").read_text())["skipped"] == []
    assert not (folder / f"{AOI}_dj2027_composite.tif").exists()  # choosing downloads nothing
    with pytest.raises(SystemExit, match="no item check"):
        gb.main(AOI, "dj2028")
    pass_item_check(folder)
    gb.main(AOI, "dj2028")
    assert P.sha256(folder / f"{AOI}_dj2027_composite.tif") == P.sha256(comp)


def test_wrong_hash_stops(gb):
    folder = annual.work_dir(AOI, "dj2026")
    gb.main(AOI, "dj2026", choose_only=True)
    pass_item_check(folder)
    (folder / "inputs").mkdir()
    (folder / "inputs" / f"{AOI}_t2_composite.tif").write_bytes(b"not the published file")
    with pytest.raises(SystemExit, match="sha256 of"):
        gb.main(AOI, "dj2026")
    assert not (folder / f"{AOI}_dj2025_composite.tif").exists()


def test_a_folder_keeps_its_before_season(gb):
    gb.releases["audit-2027-hasdeo"] = manifest("dj2027")
    gb.main(AOI, "dj2028", choose_only=True)
    gb.releases["audit-2027-hasdeo"] = manifest("dj2027", gate="INSUFFICIENT_DATA")
    gb.releases["audit-2026-hasdeo"] = manifest("dj2026")
    with pytest.raises(SystemExit, match="was made for"):  # the choice changed: use another work folder
        gb.main(AOI, "dj2028", choose_only=True)
