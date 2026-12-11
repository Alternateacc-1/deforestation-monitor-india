"""Branches of scripts/annual_run.sh, with a stand-in for python that logs the stages and plays the gate's result.

Needs bash (the CI image has it; on Windows the bash of Git for Windows is used, else the test is skipped).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# python one-liners (-c) go to the real python; a stage script only adds a log line, and the before choice and the
# gate write the JSON the run script reads
STUB = """#!/usr/bin/env bash
if [ "$1" = "-c" ]; then exec "$REAL_PY" "$@"; fi
echo "$(basename "$1") ${*:2}" >> "$STUB_LOG"
folder="$WORK_DIR/hasdeo_large/$RUN_YEAR"
mkdir -p "$folder"
case "$(basename "$1")" in
  get_before_composite.py)
    if [ "${4:-}" = "--choose-only" ]; then echo '{"season": "dj2025"}' > "$folder/before_choice.json"; fi ;;
  make_dry_inputs.py)
    if [ -z "${4:-}" ]; then echo '{"season": "dj2025"}' > "$folder/before_choice.json"; fi ;;
  quality_gate.py)
    if [ "${5:-}" = "--items-only" ]; then status=$ITEMS; else status=$GATE; fi
    if [ "$status" = "NONE" ]; then exit 0; fi
    echo "{\\"status\\": \\"$status\\"}" > "$folder/gate.json"
    if [ "$status" = "ERROR" ]; then exit 1; fi ;;
esac
"""


def find_bash():
    if sys.platform != "win32":
        return shutil.which("bash")
    git = shutil.which("git")  # Windows: the bash of Git for Windows, not the WSL one in System32
    for folder in Path(git).resolve().parents if git else []:
        if (folder / "bin" / "bash.exe").is_file() and (folder / "usr" / "bin").is_dir():
            return str(folder / "bin" / "bash.exe")
    return None


BASH = find_bash()


def run(tmp_path, items, gate="PASS", aoi="hasdeo_large", dry=None, year="2026"):
    stub = tmp_path / "fakepy"
    stub.write_text(STUB, newline="\n")
    stub.chmod(0o755)
    log = tmp_path / "log.txt"
    log.write_text("")
    env = {
        **os.environ,
        "PY": stub.as_posix(),
        "REAL_PY": Path(sys.executable).as_posix(),
        "PYTHONPATH": str(REPO / "src"),
        "MODEL_DIR": str(tmp_path),
        "WORK_DIR": tmp_path.as_posix(),
        "STUB_LOG": log.as_posix(),
        "ITEMS": items,
        "GATE": gate,
        "RUN_YEAR": year,
    }
    env.pop("DRY_RUN", None)
    if dry is not None:
        env["DRY_RUN"] = dry
    done = subprocess.run([BASH, "scripts/annual_run.sh", aoi, year], cwd=REPO, env=env, capture_output=True)
    lines = log.read_text().splitlines()
    stages = [
        line.split()[0]
        + (" items" if "--items-only" in line else "")
        + (" choose" if "--choose-only" in line else "")
        + (" after" if "--after-composite" in line else "")
        for line in lines
    ]
    return done.returncode, stages, done.stderr.decode()


START = ["estimate_download.py", "get_before_composite.py choose", "quality_gate.py items"]
DOWNLOAD = ["get_before_composite.py", "fetch_composite.py", "quality_gate.py"]
MAPS = ["predict_pair.py", "make_yearly_change.py", "make_shared_change.py", "make_patches.py"]
END = ["drift_report.py", "make_release.py"]

pytestmark = pytest.mark.skipif(BASH is None, reason="no bash found")


@pytest.mark.parametrize(
    "items, gate, ok, stages",
    [
        ("ITEMS_OK", "PASS", True, START + DOWNLOAD + MAPS + END),
        ("INSUFFICIENT_DATA", "PASS", True, START + END),  # too few items: nothing downloaded
        ("ITEMS_OK", "INSUFFICIENT_DATA", True, START + DOWNLOAD + END),
        ("ITEMS_OK", "ERROR", False, START + DOWNLOAD),
        ("ITEMS_OK", "NOT_CHECKED", False, START + DOWNLOAD),
        ("ITEMS_OK", "NONE", False, START + DOWNLOAD),  # no gate.json written
        ("PASS", "PASS", False, START),  # only ITEMS_OK or INSUFFICIENT_DATA may follow the item check
        ("ERROR", "PASS", False, START),
        ("NONE", "PASS", False, START),
    ],
)
def test_branches(tmp_path, items, gate, ok, stages):
    code, ran, _ = run(tmp_path, items, gate)
    assert (code == 0) == ok
    assert ran == stages


def test_no_placeholder_status_left():
    text = (REPO / "scripts" / "annual_run.sh").read_text("utf-8")
    assert "NOT_CHECKED" not in text and "quality_gate.py" in text and "drift_report.py" in text


@pytest.mark.parametrize("aoi", ["hasdeo", "nowhere"])  # the 10 km box has no slug; an unknown name
def test_a_region_without_a_tag_name_stops_first(tmp_path, aoi):
    code, ran, err = run(tmp_path, "ITEMS_OK", aoi=aoi)
    assert code != 0 and ran == []
    assert "stop:" in err and "Traceback" not in err


DRY_START = ["make_dry_inputs.py", "quality_gate.py items"]
DRY_DOWNLOAD = ["get_before_composite.py", "make_dry_inputs.py after", "quality_gate.py"]


@pytest.mark.parametrize(
    "items, gate, ok, stages",
    [
        ("ITEMS_OK", "PASS", True, DRY_START + DRY_DOWNLOAD + MAPS + END),
        ("ITEMS_OK", "ERROR", False, DRY_START + DRY_DOWNLOAD),
    ],
)
def test_dry_run_replaces_only_the_network_stages(tmp_path, items, gate, ok, stages):
    code, ran, _ = run(tmp_path, items, gate, dry="1")
    assert (code == 0) == ok
    assert ran == stages


def test_a_real_run_stops_in_a_dry_run_folder(tmp_path):
    folder = tmp_path / "hasdeo_large" / "2026"
    folder.mkdir(parents=True)
    (folder / "dry_run.json").write_text("{}")
    code, ran, err = run(tmp_path, "ITEMS_OK")
    assert code != 0 and ran == [] and "holds a dry run" in err


def test_dry_run_must_be_0_or_1(tmp_path):
    code, ran, err = run(tmp_path, "ITEMS_OK", dry="yes")
    assert code == 2 and ran == [] and "DRY_RUN must be 0 or 1" in err


def test_only_a_dry_run_may_start_before_its_season_is_over(tmp_path):
    # the season of 2099 is not over; a real run stops before anything, a dry run (no images) goes through
    code, ran, err = run(tmp_path, "ITEMS_OK", year="2099")
    assert code == 2 and ran == [] and "not over yet" in err
    code, ran, err = run(tmp_path, "ITEMS_OK", dry="1", year="2099")
    assert code == 0, err
    assert ran == DRY_START + DRY_DOWNLOAD + MAPS + END
