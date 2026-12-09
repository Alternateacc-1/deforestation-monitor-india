"""The "before" composite of a yearly run: the published composite of the earlier season, checked by sha256.

Usage: python scripts/data/get_before_composite.py <aoi> <before> <after> [--before-tag TAG]
A season with a published Phase 1 composite (release composites-v1, e.g. dj2025 = t2) is checked against
models/composites-v1.sha256. Any later season comes from the yearly release of that season (default tag
audit-<year of before>; a re-run such as audit-2026-r2 is given with --before-tag) and is checked against the
sha256 in that release's run_manifest.json, which must be for the same AOI and season; the manifest is always read
from the release itself, never from a local copy. The composite is taken from the work folder's inputs/ if it is
there, else downloaded from the release; then copied to <aoi>_<before>_composite.tif in the work folder. A missing
file or a wrong hash stops the run.
"""

import argparse
import json
import re
import shutil
import urllib.request

from defmon import annual, seasons
from defmon.predict import read_hash_list, sha256


def fetch(path, url):
    """`path` if it exists, else downloaded from `url` (plain release URL, no login)."""
    if not path.is_file():
        print(f"downloading {url}", flush=True)
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as f:
            shutil.copyfileobj(response, f)
        tmp.replace(path)
    return path


def release_manifest(tag):
    """run_manifest.json of a yearly release, read from the release every time (it says which hash is right)."""
    url = f"{annual.RELEASES_URL}/{tag}/run_manifest.json"
    print(f"reading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.loads(response.read())


def expected_hash(aoi, before, tag):
    """(release tag, file name, sha256) the before composite must have."""
    name = seasons.composites_v1_name(aoi, before)
    if name:
        return "composites-v1", name, read_hash_list(seasons.COMPOSITES_V1)[name]
    tag = tag or f"audit-{seasons.year(before)}"
    if not re.fullmatch(rf"audit-{seasons.year(before)}(-r\d+)?", tag):
        raise SystemExit(f"stop: {tag} is not a yearly release of {before} (pilot and dry-run releases are never used)")
    name = f"{aoi}_{before}_composite.tif"
    manifest = release_manifest(tag)
    if manifest["aoi"] != aoi or manifest["after"]["season"] != before:
        raise SystemExit(f"stop: the run_manifest.json of {tag} is not for {aoi} {before}")
    if name not in manifest["files"]:
        raise SystemExit(f"stop: {tag} has no {name} (no composite published for {before})")
    return tag, name, manifest["files"][name]["sha256"]


def main(aoi, before, after, before_tag=None):
    folder = annual.work_dir(aoi, after)
    annual.check_pair(folder, aoi, before, after)
    inputs = folder / "inputs"
    tag, name, want = expected_hash(aoi, before, before_tag)
    dest = folder / f"{aoi}_{before}_composite.tif"
    record = folder / "before.json"
    params = {"tag": tag, "file": name, "sha256": want}
    if annual.up_to_date(record, {}, params):
        print(f"before composite {dest.name}: up to date, skipped")
        return
    src = fetch(inputs / name, f"{annual.RELEASES_URL}/{tag}/{name}")
    got = sha256(src)
    if got != want:
        raise SystemExit(f"stop: sha256 of {src} is {got}, {tag} lists {want}")
    shutil.copyfile(src, dest)
    annual.write_record(record, {}, params, [dest])
    print(f"before composite {name} from {tag}: sha256 {got} OK, saved {dest.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="checked before composite of a yearly run", allow_abbrev=False)
    parser.add_argument("aoi")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--before-tag", help="yearly release of the before season, default audit-<year>")
    args = parser.parse_args()
    main(args.aoi, args.before, args.after, args.before_tag)
