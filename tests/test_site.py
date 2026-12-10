"""Site build: which releases may reach the site, and what may be copied. No network (answers are faked)."""

import hashlib
import importlib.util
import io
import json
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


def test_build_takes_patches_and_chips_only(answers, tmp_path):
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
def test_a_release_not_marked_as_a_real_pass_is_left_out(answers, tmp_path, kw):
    answers[bs.API + "1"] = json.dumps([release("audit-2026-hasdeo")]).encode()
    answers[bs.API + "2"] = b"[]"
    add_release(answers, "audit-2026-hasdeo", [("x_patches.geojson", b"{}")], **kw)
    bs.build(tmp_path / "site")
    assert json.loads((tmp_path / "site" / "layers.json").read_text()) == []


def test_a_changed_file_or_a_folder_in_the_zip_stops(answers, tmp_path):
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
