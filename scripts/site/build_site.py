"""Build the static site folder from the published yearly releases.

Usage: python scripts/site/build_site.py <out folder>
Python standard library only (it runs on the plain runner). The release list comes from the GitHub API (with
GITHUB_TOKEN if it is set, for the rate limit). Only published, non-pre-release releases tagged
audit-<year>-<region> or audit-<year>-<region>-rN are kept, the latest re-run of each year and region; drafts,
pre-releases, dryrun-* and pilot-* releases never reach the site. Each kept release's run_manifest.json is read by
plain URL: a PASS run that is not a dry run gives a layer (the patches GeoJSON and the chip PNGs, both checked
against the manifest's sha256), an INSUFFICIENT_DATA year is listed with no maps, anything else is left out.
No raster file (.tif) is ever copied; the pictures in site/basemap/ are committed display copies (make_basemap.py),
and a build only copies them. layers.json lists what was used; the build stops if the folder holds a .tif or is
larger than 200 MB.

The story sections of the page use one release only, named by its tag (STORY_TAG, never "the latest"):
data/story.json holds its patches, the mapped area (its STAC item geometry), its change-layer statement (from its
summary.md), and the 80 Hasdeo validation points of that map with their stratum, answers and whether the map marked
change there (reference/, committed files), plus per-stratum counts computed from them, the Singrauli bounding box and
the sha256 list of the released models (models/); its patch chips go to data/story/chips/, and the untouched patch file
with its published sha256 to data/story/ (the page lets the browser check it). Later releases change only
layers.json.

data/build.json records the commit the site is built from, its date, and the run of the tests workflow for that commit
as it stood at build time (null if there is none). It names no other workflow and is not updated afterwards.
"""

import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = "Alternateacc-1/deforestation-monitor-india"
API = f"https://api.github.com/repos/{REPO}/releases?per_page=100&page="
RUNS = f"https://api.github.com/repos/{REPO}/actions/workflows/tests.yml/runs?per_page=1&head_sha="
DOWNLOAD = f"https://github.com/{REPO}/releases/download"
# a re-run tag starts at -r2 (the first run has no suffix), so -r0 and -r1 are not yearly tags
TAG = re.compile(r"audit-(\d{4})-([a-z][a-z0-9]*)(?:-r([2-9]|[1-9]\d+))?")
CHIP = re.compile(r"[A-Za-z0-9_.-]+\.png")  # a plain file name, no folder
MAX_MB = 200
SITE = Path(__file__).resolve().parents[2] / "site"
STORY_TAG = "audit-2026-hasdeo"
REF = Path(__file__).resolve().parents[2] / "reference" / "hasdeo_large_dj2025_dj2026_9b_draw1"
ANSWERS = {"forest", "non-forest", "unsure"}
MAPPED = {"1a", "1b"}  # strata inside the U-Net's mapped change (docs/PREREGISTRATION.md, 2026-12-11)
SINGRAULI = [82.297, 23.954, 82.578, 24.212]  # bbox in configs/aois.yaml (a test compares them; no yaml in the stdlib)
MODEL_TAG = "models-v2"
MODEL_SUMS = Path(__file__).resolve().parents[2] / "models" / f"{MODEL_TAG}.sha256"


def get(url, token=True):
    headers = {"User-Agent": "site-build"}
    if token and url.startswith("https://api.github.com/") and os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
        return response.read()


def list_releases():
    releases, page = [], 1
    while True:
        batch = json.loads(get(API + str(page)))
        if not batch:
            return releases
        releases += batch
        page += 1


def select(releases):
    """(year, region, tag) of the latest published, non-pre-release audit release of each year and region."""
    latest = {}
    for r in releases:
        m = TAG.fullmatch(r["tag_name"])
        if r["draft"] or r["prerelease"] or not m:
            continue
        key, run = (int(m[1]), m[2]), int(m[3] or 1)
        if key not in latest or run > latest[key][0]:
            latest[key] = (run, r["tag_name"])
    return [(year, region, tag) for (year, region), (run, tag) in sorted(latest.items())]


def fetch_checked(tag, name, manifest):
    data = get(f"{DOWNLOAD}/{tag}/{name}")
    if hashlib.sha256(data).hexdigest() != manifest["files"][name]["sha256"]:
        raise SystemExit(f"stop: {name} of {tag} does not match its run_manifest.json")
    return data


def add_layer(out, year, region, tag):
    """The layers.json entry of one release (None if it is left out), with its files in out/data/<tag>/."""
    manifest = json.loads(get(f"{DOWNLOAD}/{tag}/run_manifest.json"))
    entry = {"tag": tag, "year": year, "region": region}
    if manifest.get("dry_run") is not False:  # every yearly manifest says dry_run false
        print(f"{tag}: left out (not marked as a real run)")
        return None
    if manifest.get("gate") == "INSUFFICIENT_DATA":
        return {**entry, "maps": False}
    if manifest.get("gate") != "PASS":
        print(f"{tag}: left out (gate {manifest.get('gate')})")
        return None
    folder = out / "data" / tag
    (folder / "chips").mkdir(parents=True)
    [patches] = [n for n in manifest["files"] if n.endswith("_patches.geojson")]
    (folder / patches).write_bytes(fetch_checked(tag, patches, manifest))
    with zipfile.ZipFile(io.BytesIO(fetch_checked(tag, "chips.zip", manifest))) as z:
        for name in z.namelist():
            if not CHIP.fullmatch(name):
                raise SystemExit(f"stop: {name} in chips.zip of {tag} is not a plain PNG name")
            (folder / "chips" / name).write_bytes(z.read(name))
    return {**entry, "maps": True, "patches": f"data/{tag}/{patches}", "chips": f"data/{tag}/chips/"}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def story_points():
    """The 80 validation points of the story map: position from the key, stratum and answers from the scored file."""
    key = {r["point_id"]: r for r in read_csv(f"{REF}_key.csv")}
    points = []
    for r in read_csv(f"{REF}_scored.csv"):
        k = key.pop(r["point_id"])
        if k["stratum"] != r["stratum"] or {r["my_label_t1"], r["my_label_t2"]} - ANSWERS:
            raise SystemExit(f"stop: point {r['point_id']} differs between the key and the scored file")
        result = {"1.0": "loss", "0.0": "not loss", "": "undecided"}[r["ref"]]
        points.append(
            {
                "id": int(r["point_id"]),
                "lat": float(k["lat"]),
                "lon": float(k["lon"]),
                "stratum": r["stratum"],
                "mapped": r["stratum"] in MAPPED,
                "person": [r["my_label_t1"], r["my_label_t2"]],
                "result": result,
            }
        )
    if key:
        raise SystemExit("stop: the key has points that are not in the scored file")
    return points


def stratum_counts(points):
    """Points, decided points, loss and undecided per stratum (decided = loss or not loss)."""
    counts = {}
    for p in points:
        c = counts.setdefault(p["stratum"], {"points": 0, "decided": 0, "loss": 0, "undecided": 0})
        c["points"] += 1
        c["decided"] += p["result"] != "undecided"
        c["loss"] += p["result"] == "loss"
        c["undecided"] += p["result"] == "undecided"
    return dict(sorted(counts.items()))


def model_files():
    """File name and sha256 of the released model weights (the other files of the release are left out)."""
    rows = [line.split() for line in MODEL_SUMS.read_text().splitlines()]
    return [{"file": n, "sha256": d} for d, n in rows if n.startswith(("unet_", "lgbm_"))]


def change_statement(summary):
    """The change-layer statement of a release summary.md (the paragraph that starts "Change layer: ")."""
    [line] = [x for x in summary.splitlines() if x.startswith("Change layer: ")]
    return line.removeprefix("Change layer: ")


def build_story(out, releases):
    """data/story.json and data/story/chips/ from the release STORY_TAG and the committed reference files."""
    by_tag = {r["tag_name"]: r for r in releases}
    story = by_tag.get(STORY_TAG)
    if story is None or story["draft"] or story["prerelease"]:
        raise SystemExit(f"stop: {STORY_TAG} is not a published release")
    manifest = json.loads(get(f"{DOWNLOAD}/{STORY_TAG}/run_manifest.json"))
    if manifest.get("dry_run") is not False or manifest.get("gate") != "PASS":
        raise SystemExit(f"stop: {STORY_TAG} is not a real PASS run")
    names = manifest["files"]
    [patches_name] = [n for n in names if n.endswith("_patches.geojson")]
    seasons = [manifest["before"]["season"], manifest["after"]["season"]]
    area_name = f"{manifest['aoi']}_{seasons[1]}.json"  # STAC item of the new season: the grid outline
    raw = fetch_checked(STORY_TAG, patches_name, manifest)
    patches = json.loads(raw)
    area = json.loads(fetch_checked(STORY_TAG, area_name, manifest))
    summary = fetch_checked(STORY_TAG, "summary.md", manifest).decode()
    chips = out / "data" / "story" / "chips"
    chips.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(fetch_checked(STORY_TAG, "chips.zip", manifest))) as z:
        for name in z.namelist():
            if not CHIP.fullmatch(name):
                raise SystemExit(f"stop: {name} in chips.zip of {STORY_TAG} is not a plain PNG name")
            (chips / name).write_bytes(z.read(name))
    (out / "data" / "story" / patches_name).write_bytes(raw)
    file = {"name": patches_name, "path": f"data/story/{patches_name}", "sha256": names[patches_name]["sha256"]}
    keep = ("id", "area_ha", "chip_before", "chip_after")
    points = story_points()
    data = {
        "tag": STORY_TAG,
        "seasons": seasons,
        "file": file,
        "area": area["geometry"],
        "patches": [
            {"type": "Feature", "properties": {k: f["properties"][k] for k in keep}, "geometry": f["geometry"]}
            for f in patches["features"]
        ],
        "statement": change_statement(summary),
        "singrauli": SINGRAULI,
        "models": {"tag": MODEL_TAG, "files": model_files()},
        "strata_pixels": json.loads(Path(f"{REF}_strata.json").read_text())["N_h"],
        "counts": stratum_counts(points),
        "points": points,
    }
    (out / "data" / "story.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")


def git(*args):
    return subprocess.check_output(["git", "-C", str(SITE.parent), *args], text=True).strip()


def run_of(commit):
    """The latest run of the tests workflow for a commit, or None. The page can do without it, so nothing stops here."""
    for token in (True, False):  # the token of the pages workflow may not read runs; anyone may, in a public repository
        try:
            runs = json.loads(get(RUNS + commit, token))["workflow_runs"]
        except (urllib.error.URLError, TimeoutError):
            continue
        return {"url": runs[0]["html_url"], "conclusion": runs[0]["conclusion"]} if runs else None
    return None


def build_record(out):
    commit = git("rev-parse", "HEAD")
    record = {
        "commit": commit,
        "date": git("log", "-1", "--format=%cI"),
        "changed": bool(git("status", "--porcelain", "--untracked-files=no")),
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": run_of(commit),
    }
    (out / "data").mkdir(exist_ok=True)
    (out / "data" / "build.json").write_text(json.dumps(record, indent=1) + "\n")


def check_site(out):
    files = [p for p in out.rglob("*") if p.is_file()]
    if any(p.suffix.lower() in (".tif", ".tiff") for p in files):
        raise SystemExit("stop: a raster is in the site folder")
    if sum(p.stat().st_size for p in files) > MAX_MB * 1e6:
        raise SystemExit(f"stop: the site folder is larger than {MAX_MB} MB")


def build(out):
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SITE, out)
    releases = list_releases()
    build_story(out, releases)
    build_record(out)
    layers = []
    for year, region, tag in select(releases):
        entry = add_layer(out, year, region, tag)
        if entry:
            layers.append(entry)
    (out / "layers.json").write_text(json.dumps(layers, indent=1) + "\n")
    check_site(out)
    print("layers: " + (", ".join(e["tag"] for e in layers) if layers else "none"))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: build_site.py <out folder>")
    build(Path(sys.argv[1]))
