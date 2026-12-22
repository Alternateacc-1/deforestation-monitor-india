"""Site build: which releases may reach the site, and what may be copied. No network (answers are faked)."""

import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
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
    monkeypatch.setattr(bs, "build_record", lambda out: None)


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


def test_the_build_record_names_the_commit_and_its_own_test_run(monkeypatch, tmp_path):
    facts = {"rev-parse": "a" * 40, "log": "2026-12-20T23:18:52+01:00", "status": " M site/app.js"}
    monkeypatch.setattr(bs, "git", lambda *args: facts[args[0]])
    run = {"html_url": "https://github.com/x/actions/runs/1", "conclusion": None, "name": "tests"}
    asked = []

    def get(url, token=True):
        asked.append((url, token))
        if token:  # as the token of the pages workflow may answer
            raise bs.urllib.error.HTTPError(url, 403, "no", None, None)
        return json.dumps({"workflow_runs": [run] if len(asked) < 3 else []}).encode()

    monkeypatch.setattr(bs, "get", get)
    bs.build_record(tmp_path)
    record = json.loads((tmp_path / "data" / "build.json").read_text())
    assert record["commit"] == "a" * 40 and record["date"] == facts["log"] and record["changed"] is True
    assert record["run"] == {"url": run["html_url"], "conclusion": None}
    assert all("/workflows/tests.yml/runs?" in url and url.endswith("head_sha=" + "a" * 40) for url, _ in asked)
    assert bs.run_of("a" * 40) is None  # no run yet, as for a commit that is not pushed

    def offline(url, token=True):
        raise bs.urllib.error.URLError("offline")

    monkeypatch.setattr(bs, "get", offline)
    assert bs.run_of("a" * 40) is None


def test_no_commit_is_written_into_the_ci_line_and_the_command_names_the_release():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    appendix = html[html.index('id="appendix"') : html.index('id="t-miou"')]
    assert not re.search(r"/commit/|/actions/runs/|badge|33674db", appendix + SCRIPT["app.js"].replace("/commit/$", ""))
    command = re.search(r'<code id="command">(.*?)</code>', appendix, flags=re.S)[1]
    assert f"t={bs.STORY_TAG};" in command and "latest" not in appendix and "releases/download/$t" in command


def test_the_page_never_flies_closer_than_the_pictures_are_sharp():
    base = json.loads((SITE / "basemap" / "basemap.json").read_text())
    assert f"const SHARP = {base['zooms']['hasdeo'][1]};" in SCRIPT["stage.js"]
    assert SCRIPT["stage.js"].count("zoom: SHARP") == 2  # the places of the game and of Explore
    assert "Math.min(c.zoom - 0.5, SHARP)" in SCRIPT["stage.js"]  # a picked patch


def test_the_names_are_the_plain_ones():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    nav = html[html.index('<nav aria-label="Sections">') : html.index("</header>")]
    names = ["Spot the change", "Explore the map", "How accurate is it?", "How it works", "Technical details"]
    assert re.findall(r">([^<>\n]+)</(?:a|button)>", nav) == names
    for link, name in re.findall(r'<a href="#(\w+)">([^<]+)</a>', nav):  # each name of the menu heads its section
        section = html[re.search(rf'<section[^>]* id="{link}"', html).start() :]
        assert re.search(r"<h2[^>]*>([^<]+)</h2>", section)[1] == name
    assert "How a map is made, step by step</p>" in html and "Satellite pictures (not model output)" in html
    game = SCRIPT["game.js"]
    assert all(f'"{a}"' in game for a in ("Forest lost", "No forest lost", "Can't tell"))
    assert all(f"<dt>{a}</dt>" in game for a in ("You", "My check", "The model's map"))
    everything = html + "".join(SCRIPT.values())
    # the change is drawn on the picture
    assert "sheet-marks" not in html and html.index('id="sheet-change"') < html.index("<b>The gate")
    assert 'id="all-checks">See all 80 checks on the map</a>' in html
    first = html[html.index('class="slab"') : html.index('class="beat"')]
    assert "greenness rule" in first and "%" not in first  # the guess further down is not given away
    assert "Did forest go inside the small square?" in game and "Your guess: " in SCRIPT["score.js"]
    for old in (
        "Can you see it",
        "Did forest go here",
        "Fly around",
        "For reviewers",
        "It went",
        "taken apart",
        "reviewer notes",
        "Reviewer's",
    ):
        assert old not in everything, old


def test_every_reviewer_note_is_numbered_in_order():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    notes = re.findall(r'<aside class="rev memo" id="t(\d+)".*?<h3><b>T(\d+)</b>', html, flags=re.S)
    assert notes == [(str(i), str(i)) for i in range(1, len(notes) + 1)] and len(notes) == html.count("rev memo")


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


def test_mapped_is_the_two_strata_inside_the_change_map():
    points = bs.story_points()
    assert {p["stratum"] for p in points if p["mapped"]} == {"1a", "1b"}
    assert sum(p["mapped"] for p in points) == 40


def test_the_singrauli_box_and_the_model_files_are_those_of_the_repo():
    text = (REPO / "configs" / "aois.yaml").read_text(encoding="utf-8")
    [box] = re.findall(r"^  singrauli:.*?^    bbox: \[([^\]]+)\]", text, flags=re.M | re.S)
    assert [float(v) for v in box.split(",")] == bs.SINGRAULI
    sums = (REPO / "models" / "models-v2.sha256").read_text()
    files = bs.model_files()
    assert [f["file"] for f in files] == ["lgbm_all_v2.txt", *(f"unet_all_seed{i}_v2.pt" for i in range(3))]
    assert all(f"{f['sha256']}  {f['file']}" in sums for f in files)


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
    assert (tmp_path / "0" / "data" / "story" / "chips" / "p1_dj2026.png").is_file()
    # the file the page lets the browser check: the published bytes and the published sha256
    name, raw = story_files()[0]
    assert story["file"] == {"name": name, "path": f"data/story/{name}", "sha256": hashlib.sha256(raw).hexdigest()}
    assert (tmp_path / "0" / story["file"]["path"]).read_bytes() == raw


@pytest.mark.parametrize("kw", [{"prerelease": True}, {"draft": True}])
def test_the_story_stops_without_its_published_release(answers, tmp_path, kw):
    with pytest.raises(SystemExit, match="not a published release"):
        bs.build_story(tmp_path, [published("audit-2027-hasdeo")])
    with pytest.raises(SystemExit, match="not a published release"):
        bs.build_story(tmp_path, [published("audit-2026-hasdeo", **kw)])


# The page itself: its numbers, its words, its pictures.

SITE = REPO / "site"
NUMBER = re.compile(r"(?<![\w.-])\d+\.\d+(?![\w.])|\d+(?:\.\d+)?%")
SCRIPTS = [SITE / "app.js", *sorted((SITE / "js").glob("*.js"))]
SCRIPT = {p.name: p.read_text(encoding="utf-8") for p in SCRIPTS}


def page_text():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.split("<body>")[1]))


def results():
    return (REPO / "docs" / "RESULTS.md").read_text(encoding="utf-8")


def test_every_number_on_the_page_is_in_the_docs():
    sources = " ".join(
        (REPO / p).read_text(encoding="utf-8")
        for p in ["docs/RESULTS.md", "MODEL_CARD.md", "docs/PREREGISTRATION.md", "DATA_ATTRIBUTION.md"]
    )
    ruler = {"50%", "100%"}
    missing = {n for n in NUMBER.findall(page_text()) if n.rstrip("%") not in sources}
    assert not missing - ruler


def test_the_counts_in_the_text_are_those_of_the_reference_files():
    points = bs.story_points()
    text = page_text()
    undecided = [p for p in points if p["result"] == "undecided"]
    outside = [p for p in points if not p["mapped"] and p["result"] != "undecided"]
    assert f"I couldn't decide at {len(undecided)} of {len(points)}" in text
    assert f"no forest loss at the {len(outside)} places I could decide" in text
    assert not [p for p in outside if p["result"] == "loss"]
    assert "places were chosen inside mapped change, so this is not a score of the map" in SCRIPT["game.js"]
    assert text.count("12 patches of detected canopy change, 192.6 ha") == 1 and "192.6 ha mapped" in results()


def test_the_score_on_paper_appears_once_outside_reviewer_mode():
    html = (SITE / "index.html").read_text(encoding="utf-8").split("<body>")[1]
    story = re.sub(r'<(p|span|div|aside|section) class="rev[^>]*>.*?</\1>', "", html, flags=re.S)
    assert story.count("0.9989") == 1 and html.count("0.9989") > 1
    assert "0.9989" in results()


def test_the_accuracy_bands_are_those_of_the_results():
    script = (SITE / "js" / "facts.js").read_text(encoding="utf-8")
    facts = json.loads(script.split("\nexport default ")[1].strip().rstrip(";"))
    line = next(x for x in results().splitlines() if x.startswith("| Overall accuracy vs hand-labelled points"))
    for region, rows in facts.items():
        values = " / ".join(f"{v:.1f}" for v, _ in rows.values())
        errors = [f"{se:.1f}" for _, se in rows.values()]
        se = f"{errors[0]} each" if len(set(errors)) == 1 else " / ".join(errors)
        assert f"{region} {values}% (SE {se})" in line
        assert all(f"{name} {v:.1f}%" in page_text() for name, (v, _) in rows.items())


def test_scripts_hold_no_result_number_of_their_own():
    for path in SCRIPTS:
        if path.name != "facts.js":
            assert not re.findall(r"\d+\.\d%|0\.9989|93\.5|53\.8", path.read_text(encoding="utf-8")), path.name


def test_the_two_maps_accuracies_are_shown_together():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    blocks = [b for b in re.findall(r"<p\b.*?</p>", html, flags=re.S) if "53.8%" in b]
    assert len(blocks) == 4 and all("two-year" in b or "93.5%" in b for b in blocks)
    assert "Two different maps, not an improvement." in page_text()


def test_the_pictures_are_the_80_places_twice_and_match_their_sums():
    chips = SITE / "chips"
    names = {f"point{i:02d}_{s}.webp" for i in range(1, 81) for s in ("dj2025", "dj2026")}
    sums = dict(reversed(x.split("  ")) for x in (chips / "SHA256SUMS").read_text().splitlines())
    assert set(sums) == names | {"chips.json"} == {p.name for p in chips.iterdir()} - {"SHA256SUMS"}
    for name, digest in sums.items():
        assert hashlib.sha256((chips / name).read_bytes()).hexdigest() == digest, name
    info = json.loads((chips / "chips.json").read_text())
    assert set(info["point_pixel"]) == {str(i) for i in range(1, 81)}


def test_the_pictures_are_stored_lossless_at_their_full_size():
    # A lossless WebP is one VP8L block; its header holds the size. The pixels themselves were compared with the
    # composites when the pictures were made (make_point_chips.py reads every file back).
    size = json.loads((SITE / "chips" / "chips.json").read_text())["size_px"]
    for path in (SITE / "chips").glob("*.webp"):
        head = path.read_bytes()[:25]
        bits = int.from_bytes(head[21:25], "little")
        assert head[8:16] == b"WEBPVP8L" and head[20] == 0x2F, path.name
        assert ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1) == (size, size), path.name


def test_the_pictures_hold_the_pixels_of_the_composites():
    np, rasterio = pytest.importorskip("numpy"), pytest.importorskip("rasterio")
    image = pytest.importorskip("PIL.Image")
    folder = Path(os.environ.get("COMPOSITES", ""))
    info = json.loads((SITE / "chips" / "chips.json").read_text())
    key = {r["point_id"]: r for r in bs.read_csv(f"{bs.REF}_key.csv")}
    if not os.environ.get("COMPOSITES"):
        pytest.skip("set COMPOSITES to the folder with the two released composites")
    for season, c in info["composites"].items():
        with rasterio.open(folder / c["file"]) as src:
            for pid, (x, y) in info["point_pixel"].items():
                row, col = int(key[pid]["row"]) - y, int(key[pid]["col"]) - x
                bands = src.read([3, 2, 1], window=((row, row + 128), (col, col + 128))).astype("float64")
                want = np.round(np.nan_to_num(np.clip(bands / 0.3, 0, 1), nan=0) * 255).astype("uint8")
                got = np.asarray(image.open(SITE / "chips" / f"point{int(pid):02d}_{season}.webp").convert("RGB"))
                assert np.array_equal(got, want.transpose(1, 2, 0)), (pid, season)


def test_the_page_ends_with_the_open_files_and_promises_nothing():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    ending = html.split('<section class="next"')[1].split("</section>")[0]
    repo = "https://github.com/Alternateacc-1/deforestation-monitor-india"
    links = re.findall(r'href="([^"]+)"', ending)
    assert links == [repo, f"{repo}/releases/tag/audit-2026-hasdeo", f"{repo}/tree/main/reference"]
    assert "soon" not in page_text().lower() and "soon" not in " ".join(SCRIPT.values()).lower()


def test_the_site_holds_no_banned_words():
    words = ["deployed", "validated", "ground truth", "real-time", "monitoring system", "outperforms ndvi"]
    for path in [SITE / "index.html", SITE / "style.css", *SCRIPTS]:
        text = path.read_text(encoding="utf-8").lower()
        assert not [w for w in words if w in text], path.name


# The pictures of the ground (docs/PREREGISTRATION.md, 2026-12-21): only the files named there, only for display.

BASEMAP = SITE / "basemap"


def basemap_script():
    return (REPO / "scripts" / "site" / "make_basemap.py").read_text(encoding="utf-8")


def test_the_ground_pictures_come_from_the_files_of_the_entry_only():
    text = (REPO / "docs" / "PREREGISTRATION.md").read_text(encoding="utf-8")
    entry = text[text.index("**2026-12-21 - Site pictures") :]
    sums = set(re.findall(r"\b[0-9a-f]{64}\b", entry))
    info = json.loads((BASEMAP / "basemap.json").read_text())
    used = {v["sha256"]: v["file"] for v in info["sources"].values()}
    assert set(used) == sums and len(sums) == 3 and all(f"`{name}`" in entry for name in used.values())
    assert set(re.findall(r'"([0-9a-f]{64})"', basemap_script())) == sums | {info["elevation"]["sha256"]}
    # one setting per region and version, so no season has its own
    assert set(info["tone"]) == {"hasdeo natural", "singrauli natural", "hasdeo nir"}


def test_raster_layers_point_at_the_basemap_only_and_no_model_raster_is_named():
    stage = SCRIPT["stage.js"]
    tiles = re.findall(r"tiles: \[(.*?)\]", stage)
    assert len(tiles) == 2 and all("local(`basemap/" in t or 'local("basemap/' in t for t in tiles)
    assert set(re.findall(r'type: "(raster|raster-dem|hillshade|image|color-relief)"', stage)) == {
        "raster",
        "raster-dem",
    }
    assert not [p for p in SITE.rglob("*") if p.suffix.lower() in {".tif", ".tiff", ".vrt", ".jp2"}]
    for path in [SITE / "index.html", *SCRIPTS]:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"forest_prob|valid_count|_change(_05ha)?\.(tif|json)|arcgis|World_Imagery", text), (
            path.name
        )


def test_the_ground_pictures_match_their_sums():
    sums = dict(reversed(x.split("  ")) for x in (BASEMAP / "SHA256SUMS").read_text().splitlines())
    names = {p.relative_to(BASEMAP).as_posix() for p in BASEMAP.rglob("*") if p.is_file()}
    assert set(sums) == names - {"SHA256SUMS"}
    for name, digest in sums.items():
        assert hashlib.sha256((BASEMAP / name).read_bytes()).hexdigest() == digest, name
    assert {n.split("/")[0] for n in names if "/" in n} == {
        "hasdeo_dj2025",
        "hasdeo_dj2026",
        "singrauli_dj2025",
        "relief",
    }


def test_every_picture_is_named_with_its_winter_and_colours():
    text = page_text()
    assert "natural colour. A satellite picture, not model output." in SCRIPT["stage.js"]
    for name in [
        "Winter 2024-25, natural colour",
        "Winter 2025-26, natural colour",
        "false colour (near-infrared, red, green)",
    ]:
        assert name in text
    assert "Satellite pictures (not model output)" in text and "Drawn twice as high as it is" in text
    credit = "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018"
    assert credit in text and "do not incur any liability" in text
    assert text.count("not who caused it or whether it was legal") == 2


def test_the_false_colour_bands_are_in_the_order_of_the_entry():
    text = re.sub(r"\s+", " ", (REPO / "docs" / "PREREGISTRATION.md").read_text(encoding="utf-8"))
    bands = re.search(r'BANDS = \{"natural": \((.*?)\), "nir": \((.*?)\)\}', basemap_script())
    natural, nir = (re.findall(r'"(\w+)"', b) for b in bands.groups())
    order = ", ".join({"nir": "near-infrared"}.get(b, b) for b in nir)
    assert f"natural: {', '.join(natural)}; false colour: {order})" in text
    assert "near-infrared is shown as red" in page_text() and "shown as green" not in page_text()


def test_the_ground_pictures_are_a_fresh_cut_of_the_composites():
    np, rasterio = pytest.importorskip("numpy"), pytest.importorskip("rasterio")
    image = pytest.importorskip("PIL.Image")
    if not os.environ.get("COMPOSITES"):
        pytest.skip("set COMPOSITES to the folder with the released composites")
    spec = importlib.util.spec_from_file_location("make_basemap", REPO / "scripts" / "site" / "make_basemap.py")
    mb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mb)
    folder = Path(os.environ["COMPOSITES"])
    col, row, side = mb.SHEET
    for season in ("dj2025", "dj2026"):
        with rasterio.open(folder / mb.COMPOSITES["hasdeo", season][0]) as src:
            for version, suffix in (("natural", ""), ("nir", "_nir")):
                order = [src.descriptions.index(b) + 1 for b in mb.BANDS[version]]
                want = mb.colour(
                    src.read(order, window=((row, row + side), (col, col + side))), mb.TONE["hasdeo", version]
                )
                got = np.asarray(image.open(BASEMAP / f"sheet_{season}{suffix}.webp").convert("RGB")).astype(int)
                assert np.abs(got - want).mean() < 6, (season, version)  # lossy copies: close, not equal
            # two tiles at the closest zoom, cut again
            for x, y in ((5978, 3564), (5981, 3561)):
                path = BASEMAP / f"hasdeo_{season}" / "13" / str(x) / f"{y}.webp"
                data = src.read([src.descriptions.index(b) + 1 for b in mb.BANDS["natural"]])
                bands = mb.warp(data, src, (x, y, x, y), 13, mb.Resampling.bilinear)
                want = mb.picture(bands, mb.TONE["hasdeo", "natural"])
                got = np.asarray(image.open(path).convert("RGBA")).astype(int)
                seen = want[..., 3] > 0
                assert np.abs(got - want)[seen][:, :3].mean() < 6, path


def test_the_game_never_calls_an_answer_right_or_wrong():
    game = (SITE / "js" / "game.js").read_text(encoding="utf-8").lower().replace("this is not a score of the map", "")
    assert not re.search(r"\b(correct|incorrect|wrong|score|you win)\b", game)


@pytest.mark.skipif(not shutil.which("git"), reason="git is not on this machine")
def test_the_sealed_commits_are_those_of_the_history():
    git = ["git", "-C", str(REPO)]
    html = (SITE / "index.html").read_text(encoding="utf-8")
    commits = re.findall(r"/commit/([0-9a-f]{40})", html)
    assert len(commits) == 4
    if subprocess.run([*git, "cat-file", "-e", commits[0]], capture_output=True).returncode:
        pytest.skip("shallow checkout: the history is not here")
    for commit in commits:
        when = subprocess.check_output([*git, "log", "-1", "--format=%ct", commit], text=True)
        assert datetime.fromtimestamp(int(when), timezone.utc).strftime("%H:%M UTC") in html
    for commit in commits[:2]:  # the rule and the plan are in the commit the first map run used
        subprocess.run([*git, "merge-base", "--is-ancestor", commit, "e5bb965"], check=True)


def test_vendored_fonts_match_their_sums():
    fonts = SITE / "fonts"
    for line in (fonts / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((fonts / name).read_bytes()).hexdigest() == digest, name
