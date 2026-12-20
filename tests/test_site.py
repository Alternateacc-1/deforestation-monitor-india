"""Site build: which releases may reach the site, and what may be copied. No network (answers are faked)."""

import hashlib
import importlib.util
import io
import json
import re
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load_site():
    spec = importlib.util.spec_from_file_location("build_site", REPO / "scripts" / "site" / "build_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bs = load_site()


def release(tag, draft=False, prerelease=False):
    return {"tag_name": tag, "draft": draft, "prerelease": prerelease}


def test_only_published_yearly_releases_are_selected():
    releases = [
        release("audit-2026-hasdeo-r1"),  # not a tag the workflow makes (listed first: a tie would keep it)
        release("audit-2026-hasdeo"),
        release("audit-2027-hasdeo"),
        release("audit-2027-hasdeo-r2"),
        release("audit-2027-hasdeo-r3", draft=True),
        release("audit-2028-hasdeo", prerelease=True),
        release("audit-2026-singrauli"),
        release("dryrun-123"),
        release("pilot-2026-hasdeo-123", prerelease=True),
        release("pilot-2026-hasdeo-456"),  # even a published, non-pre-release pilot
        release("models-v2"),
        release("audit-2026-hasdeo-x"),
        release("audit-2026-hasdeo-r0"),
        release("audit-2026-hasdeo-r02"),
    ]
    assert bs.select(releases) == [
        (2026, "hasdeo", "audit-2026-hasdeo"),
        (2026, "singrauli", "audit-2026-singrauli"),
        (2027, "hasdeo", "audit-2027-hasdeo-r2"),
    ]


def manifest(files, gate="PASS", dry_run=False):
    return {"gate": gate, "dry_run": dry_run, "files": {n: {"sha256": hashlib.sha256(d).hexdigest()} for n, d in files}}


@pytest.fixture
def answers(monkeypatch):
    """Fake GitHub: a release list and the files of each release, by URL."""
    urls = {}

    def get(url):
        if url not in urls:
            raise AssertionError(f"unexpected request {url}")
        return urls[url]

    monkeypatch.setattr(bs, "get", get)
    return urls


@pytest.fixture
def no_story(monkeypatch):
    """Layer tests: the story release is tested on its own below."""
    monkeypatch.setattr(bs, "build_story", lambda out, releases: None)


def add_release(urls, tag, files, **kw):
    urls[f"{bs.DOWNLOAD}/{tag}/run_manifest.json"] = json.dumps(manifest(files, **kw)).encode()
    for name, data in files:
        urls[f"{bs.DOWNLOAD}/{tag}/{name}"] = data


def chips_zip(names):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n in names:
            z.writestr(n, b"png")
    return buf.getvalue()


def test_build_takes_patches_and_chips_only(answers, no_story, tmp_path):
    answers[bs.API + "1"] = json.dumps([release("audit-2026-hasdeo"), release("audit-2027-hasdeo")]).encode()
    answers[bs.API + "2"] = b"[]"
    files = [("x_patches.geojson", b"{}"), ("chips.zip", chips_zip(["a_dj2025.png"])), ("x_change.tif", b"tif")]
    add_release(answers, "audit-2026-hasdeo", files)
    add_release(answers, "audit-2027-hasdeo", [("gate.json", b"{}")], gate="INSUFFICIENT_DATA")
    out = tmp_path / "site"
    bs.build(out)
    layers = json.loads((out / "layers.json").read_text())
    assert [(e["tag"], e["maps"]) for e in layers] == [("audit-2026-hasdeo", True), ("audit-2027-hasdeo", False)]
    assert (out / "data" / "audit-2026-hasdeo" / "chips" / "a_dj2025.png").is_file()
    assert not list(out.rglob("*.tif"))


@pytest.mark.parametrize("kw", [{"dry_run": True}, {"dry_run": None}, {"gate": "ERROR"}])
def test_a_release_not_marked_as_a_real_pass_is_left_out(answers, no_story, tmp_path, kw):
    answers[bs.API + "1"] = json.dumps([release("audit-2026-hasdeo")]).encode()
    answers[bs.API + "2"] = b"[]"
    add_release(answers, "audit-2026-hasdeo", [("x_patches.geojson", b"{}")], **kw)
    bs.build(tmp_path / "site")
    assert json.loads((tmp_path / "site" / "layers.json").read_text()) == []


def test_a_changed_file_or_a_folder_in_the_zip_stops(answers, no_story, tmp_path):
    answers[bs.API + "1"] = json.dumps([release("audit-2026-hasdeo")]).encode()
    answers[bs.API + "2"] = b"[]"
    add_release(answers, "audit-2026-hasdeo", [("x_patches.geojson", b"{}"), ("chips.zip", chips_zip(["../a.png"]))])
    with pytest.raises(SystemExit, match="plain PNG name"):
        bs.build(tmp_path / "site")
    answers[f"{bs.DOWNLOAD}/audit-2026-hasdeo/x_patches.geojson"] = b"{ }"
    with pytest.raises(SystemExit, match="does not match"):
        bs.build(tmp_path / "site")


def test_site_checks(tmp_path, monkeypatch):
    (tmp_path / "a.tif").write_bytes(b"x")
    with pytest.raises(SystemExit, match="raster"):
        bs.check_site(tmp_path)
    (tmp_path / "a.tif").unlink()
    (tmp_path / "big.bin").write_bytes(b"x" * 2000)
    monkeypatch.setattr(bs, "MAX_MB", 0.001)
    with pytest.raises(SystemExit, match="larger than"):
        bs.check_site(tmp_path)


# The story sections: one release by tag, and the 80 validation points of its map.

SCORE = REPO / "reference" / "hasdeo_large_dj2025_dj2026_9b_draw1_score.txt"


def published(tag, date="2026-12-11T18:23:37Z", **kw):
    return {**release(tag, **kw), "published_at": date}


def story_files():
    summary = b"# x\n\nChange layer: The statement. Mapped areas are not loss estimates.\n\nForest layer: other.\n"
    patch = {"id": "p1", "area_ha": 1.5, "chip_before": "p1_dj2025.png", "chip_after": "p1_dj2026.png", "x": 9}
    geom = {"type": "Polygon", "coordinates": [[[82.8, 22.8], [82.81, 22.8], [82.81, 22.81], [82.8, 22.8]]]}
    patches = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": patch, "geometry": geom}]}
    return [
        ("hasdeo_large_dj2025_dj2026_patches.geojson", json.dumps(patches).encode()),
        ("hasdeo_large_dj2026.json", json.dumps({"geometry": geom}).encode()),
        ("summary.md", summary),
        ("chips.zip", chips_zip(["p1_dj2025.png", "p1_dj2026.png"])),
    ]


def add_story(urls, tag="audit-2026-hasdeo", files=None, **kw):
    urls[f"{bs.DOWNLOAD}/{tag}/run_manifest.json"] = json.dumps(
        {
            **manifest(files or story_files(), **kw),
            "aoi": "hasdeo_large",
            "before": {"season": "dj2025"},
            "after": {"season": "dj2026"},
        }
    ).encode()
    for name, data in files or story_files():
        urls[f"{bs.DOWNLOAD}/{tag}/{name}"] = data


def score_file_counts():
    pattern = r"^\s+(1a|1b|2|3|4)\s+[\d,]+ px\s+n\s+(\d+)\s+decided\s+(\d+)\s+loss\s+(\d+)\s+undecided\s+(\d+)"
    rows = re.findall(pattern, SCORE.read_text(), flags=re.M)
    keys = ("points", "decided", "loss", "undecided")
    return {s: dict(zip(keys, map(int, v))) for s, *v in rows}


def test_story_counts_are_those_of_the_score_file():
    counts = bs.stratum_counts(bs.story_points())
    assert counts == score_file_counts()
    assert set(counts) == {"1a", "1b", "2", "3", "4"}
    # the two counts the page leads with, as the score file prints them
    text = SCORE.read_text()
    assert "1a: 19 of 19 decided points loss" in text and "1b: 7 of 10 decided points loss" in text
    assert (counts["1a"]["loss"], counts["1a"]["decided"], counts["1b"]["loss"], counts["1b"]["decided"]) == (
        19,
        19,
        7,
        10,
    )


def test_story_points_are_the_80_points_of_the_key():
    points = bs.story_points()
    assert sorted(p["id"] for p in points) == list(range(1, 81))
    assert all(22.6 < p["lat"] < 23.0 and 82.6 < p["lon"] < 83.0 for p in points)


def test_the_story_uses_its_release_by_tag_and_a_later_release_changes_nothing(answers, tmp_path):
    base = [published("models-v2", "2026-12-09T14:34:23Z"), published("composites-v1", "2026-12-09T14:36:06Z")]
    base.append(published("audit-2026-hasdeo"))
    add_story(answers)
    later = [
        published("audit-2027-hasdeo", "2027-02-10T05:00:00Z"),
        published("audit-2027-hasdeo-r2", "2027-03-01T00:00:00Z"),
    ]
    add_story(answers, "audit-2027-hasdeo")
    add_story(answers, "audit-2027-hasdeo-r2")
    out = []
    for i, releases in enumerate([base, later + base]):
        (tmp_path / str(i)).mkdir()
        bs.build_story(tmp_path / str(i), releases)
        out.append((tmp_path / str(i) / "data" / "story.json").read_bytes())
    assert out[0] == out[1]
    story = json.loads(out[0])
    assert "2027" not in out[0].decode()
    assert story["tag"] == "audit-2026-hasdeo"
    assert story["statement"] == "The statement. Mapped areas are not loss estimates."
    assert story["patches"][0]["properties"] == {
        "id": "p1",
        "area_ha": 1.5,
        "chip_before": "p1_dj2025.png",
        "chip_after": "p1_dj2026.png",
    }
    assert [d["tag"] for d in story["dates"]] == ["models-v2", "composites-v1", "audit-2026-hasdeo"]
    assert (tmp_path / "0" / "data" / "story" / "chips" / "p1_dj2026.png").is_file()


@pytest.mark.parametrize("kw", [{"prerelease": True}, {"draft": True}])
def test_the_story_stops_without_its_published_release(answers, tmp_path, kw):
    with pytest.raises(SystemExit, match="not a published release"):
        bs.build_story(tmp_path, [published("audit-2027-hasdeo")])
    with pytest.raises(SystemExit, match="not a published release"):
        bs.build_story(tmp_path, [published("audit-2026-hasdeo", **kw)])


SITE = REPO / "site"
NUMBER = re.compile(r"(?<![\w.-])\d+\.\d+(?![\w.])|\d+(?:\.\d+)?%")


def page_text():
    return re.sub(r"<[^>]+>", " ", (SITE / "index.html").read_text(encoding="utf-8"))


def test_every_number_on_the_page_is_in_the_docs():
    sources = " ".join(
        (REPO / p).read_text(encoding="utf-8")
        for p in ["docs/RESULTS.md", "MODEL_CARD.md", "docs/PREREGISTRATION.md", "DATA_ATTRIBUTION.md"]
    )
    missing = {n for n in NUMBER.findall(page_text()) if n.rstrip("%") not in sources}
    assert not missing


def test_the_accuracy_dots_are_those_of_the_results():
    script = (SITE / "app.js").read_text(encoding="utf-8")
    block = script[script.index("const ACCURACY") : script.index("];", script.index("const ACCURACY"))]
    rows = re.findall(r'\["([^"]+)", "\w+", ([\d.]+), ([\d.]+)\]', block)
    assert len(rows) == 6
    results = (REPO / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    for _, value, se in rows:
        assert f"{float(value):.1f}" in results and f"{float(se):.1f}" in results


def test_the_site_holds_no_raster_and_no_banned_words():
    assert not [p for p in SITE.rglob("*") if p.suffix.lower() in {".tif", ".tiff", ".vrt", ".jp2"}]
    words = ["deployed", "validated", "ground truth", "real-time", "monitoring system", "outperforms ndvi"]
    for name in ["index.html", "app.js", "style.css"]:
        text = (SITE / name).read_text(encoding="utf-8").lower()
        assert not [w for w in words if w in text], name
