"""The "before" composite of a yearly run: the latest earlier season with a published composite, checked by sha256.

Usage: python scripts/data/get_before_composite.py <aoi> <after> [--choose-only]
The seasons before <after> are tried one at a time, newest first. A season with a Phase 1 composite (release
composites-v1, e.g. dj2025 = t2) is checked against models/composites-v1.sha256. A later season needs its yearly
release: tag audit-<year>-<slug>, or its latest re-run audit-<year>-<slug>-rN (built by annual.release_tag; the slug
is the short region name in configs/aois.yaml). That release's run_manifest.json is always read from the release
itself and must be for this AOI and season. A PASS release gives the composite and its
sha256; an INSUFFICIENT_DATA release has no composite, so the season before it is tried (the interval gets longer);
a missing release or any other state stops the run.
--choose-only reads only these small files and writes the choice to before_choice.json (the season pair to
pair.json); it downloads nothing. Without it the choice is read from before_choice.json, the quality gate's item
check must have passed, and the composite is taken from the work folder's inputs/ if it is there, else downloaded
from the release, then copied to <aoi>_<season>_composite.tif in the work folder. A wrong hash stops the run.
"""

import argparse
import json
import shutil
import urllib.error
import urllib.request

from defmon import annual, seasons
from defmon.predict import read_hash_list, sha256

# season of the first yearly release; earlier seasons only have the Phase 1 composites. This holds for every AOI,
# so a region added later needs its own published composite of dj2026 or a composites-v1 file to start from.
FIRST_YEARLY = 2026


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
    """run_manifest.json of a release, read from the release every time; None only if GitHub answers 404 (no such
    release). Any other error stops the run, so a release is never skipped because of a network problem."""
    url = f"{annual.RELEASES_URL}/{tag}/run_manifest.json"
    print(f"reading {url}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def latest_release(aoi, year):
    """(tag, manifest) of the latest yearly release of `aoi` for `year`, or (None, None) if there is none.

    Re-runs are numbered -r2, -r3, ...; yearly releases are never deleted, so the numbers have no gaps.
    """
    found, run = (None, None), 1
    while True:
        tag = annual.release_tag(aoi, year, run)
        manifest = release_manifest(tag)
        if manifest is None:
            return found
        found = (tag, manifest)
        run += 1


def choose(aoi, after):
    """(season, release tag, file name, sha256, skipped) of the before composite; skipped = the insufficient-data
    releases stepped over on the way, newest first, as {"season", "tag"} (the summary names them)."""
    y = seasons.year(after) - 1
    skipped = []
    while True:
        season = seasons.key(y)
        name = seasons.composites_v1_name(aoi, season)
        if name:
            return season, "composites-v1", name, read_hash_list(seasons.COMPOSITES_V1)[name], skipped
        if y < FIRST_YEARLY:
            raise SystemExit(f"stop: no published composite of {aoi} for any season before {after}")
        tag, manifest = latest_release(aoi, y)
        if tag is None:
            raise SystemExit(f"stop: no release {annual.release_tag(aoi, y)}; that year must be published first")
        if manifest.get("aoi") != aoi or manifest.get("after", {}).get("season") != season:
            raise SystemExit(f"stop: the run_manifest.json of {tag} is not for {aoi} {season}")
        if manifest.get("gate") == "INSUFFICIENT_DATA":
            print(f"{tag}: insufficient data, no composite; trying the season before")
            skipped.append({"season": season, "tag": tag})
            y -= 1
            continue
        name = f"{aoi}_{season}_composite.tif"
        if manifest.get("gate") != "PASS" or name not in manifest.get("files", {}):
            raise SystemExit(f"stop: {tag} is not a PASS release with {name}")
        return season, tag, name, manifest["files"][name]["sha256"], skipped


def main(aoi, after, choose_only=False):
    folder = annual.work_dir(aoi, after)
    choice_path = folder / "before_choice.json"
    if choose_only:
        season, tag, name, want, skipped = choose(aoi, after)
        annual.check_pair(folder, aoi, season, after)
        choice = {"season": season, "tag": tag, "file": name, "sha256": want, "skipped": skipped}
        choice_path.write_text(json.dumps(choice, indent=1) + "\n")
        print(f"before season {season}: {name} from {tag}")
        return

    if not choice_path.is_file():
        raise SystemExit(f"stop: no {choice_path.name} in {folder}: run with --choose-only first")
    choice = json.loads(choice_path.read_text())
    annual.check_pair(folder, aoi, choice["season"], after)
    annual.require_item_check(folder)  # nothing is downloaded in a year with too few items
    dest = folder / f"{aoi}_{choice['season']}_composite.tif"
    record = folder / "before.json"
    if annual.up_to_date(record, {}, choice):
        print(f"before composite {dest.name}: up to date, skipped")
        return
    src = fetch(folder / "inputs" / choice["file"], f"{annual.RELEASES_URL}/{choice['tag']}/{choice['file']}")
    got = sha256(src)
    if got != choice["sha256"]:
        raise SystemExit(f"stop: sha256 of {src} is {got}, {choice['tag']} lists {choice['sha256']}")
    shutil.copyfile(src, dest)
    annual.write_record(record, {}, choice, [dest])
    print(f"before composite {choice['file']} from {choice['tag']}: sha256 {got} OK, saved {dest.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="checked before composite of a yearly run", allow_abbrev=False)
    parser.add_argument("aoi")
    parser.add_argument("after")
    parser.add_argument("--choose-only", action="store_true", help="choose and record the before season only")
    args = parser.parse_args()
    main(args.aoi, args.after, args.choose_only)
