"""Build the static site folder from the published yearly releases.

Usage: python scripts/site/build_site.py <out folder>
Python standard library only (it runs on the plain runner). The release list comes from the GitHub API (with
GITHUB_TOKEN if it is set, for the rate limit). Only published, non-pre-release releases tagged
audit-<year>-<region> or audit-<year>-<region>-rN are kept, the latest re-run of each year and region; drafts,
pre-releases, dryrun-* and pilot-* releases never reach the site. Each kept release's run_manifest.json is read by
plain URL: a PASS run that is not a dry run gives a layer (the patches GeoJSON and the chip PNGs, both checked
against the manifest's sha256), an INSUFFICIENT_DATA year is listed with no maps, anything else is left out.
No raster is ever copied. layers.json lists what was used; the build stops if the folder holds a .tif or is larger
than 200 MB.
"""

import hashlib
import io
import json
import os
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = "Alternateacc-1/deforestation-monitor-india"
API = f"https://api.github.com/repos/{REPO}/releases?per_page=100&page="
DOWNLOAD = f"https://github.com/{REPO}/releases/download"
# a re-run tag starts at -r2 (the first run has no suffix), so -r0 and -r1 are not yearly tags
TAG = re.compile(r"audit-(\d{4})-([a-z][a-z0-9]*)(?:-r([2-9]|[1-9]\d+))?")
CHIP = re.compile(r"[A-Za-z0-9_.-]+\.png")  # a plain file name, no folder
MAX_MB = 200
SITE = Path(__file__).resolve().parents[2] / "site"


def get(url):
    headers = {"User-Agent": "site-build"}
    if url.startswith("https://api.github.com/") and os.environ.get("GITHUB_TOKEN"):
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


def check_site(out):
    files = [p for p in out.rglob("*") if p.is_file()]
    if any(p.suffix.lower() in (".tif", ".tiff") for p in files):
        raise SystemExit("stop: a raster is in the site folder")
    if sum(p.stat().st_size for p in files) > MAX_MB * 1e6:
        raise SystemExit(f"stop: the site folder is larger than {MAX_MB} MB")


def build(out):
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copyfile(SITE / "index.html", out / "index.html")
    layers = []
    for year, region, tag in select(list_releases()):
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
