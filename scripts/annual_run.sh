#!/usr/bin/env bash
# One yearly run for one region: the Dec-Jan season of <year> against the latest earlier season with a published
# composite (normally the one a year before; after a year with insufficient data the interval is longer).
# Usage: PY=<python of the project environment> MODEL_DIR=<folder with the models-v2 files> \
#        bash scripts/annual_run.sh <aoi> <year>
# Runs from the repository root whatever the current folder (PY and MODEL_DIR: absolute paths). Every stage writes
# into WORK_DIR/<aoi>/<year>/ (default work/); the download and map stages skip themselves when their inputs have not
# changed, so a failed run can be started again (the gate and the drift report are always redone). The log shows
# status lines, file names and hashes only; areas, counts and shares are in the files.
# The data-quality gate decides the path: too few items -> nothing is downloaded; PASS -> maps; INSUFFICIENT_DATA ->
# a release with the gate and drift reports only; ERROR or any other status -> the run stops.
# DRY_RUN=1: synthetic inputs (scripts/data/make_dry_inputs.py) instead of the estimate, the before choice and the
# download; every other stage is the real one. A dry run works in WORK_DIR (default work-dry/), and a real run stops
# in a folder that holds dry-run files. A dry run may start before its season is over.
set -euo pipefail

if [ $# -ne 2 ]; then
  echo "usage: bash scripts/annual_run.sh <aoi> <year>" >&2
  exit 2
fi
AOI=$1
YEAR=$2
if ! [[ $AOI =~ ^[a-z0-9_]+$ ]]; then  # the name also goes into a python command below
  echo "aoi must be lower-case letters, digits and _, got $AOI" >&2
  exit 2
fi
if ! [[ $YEAR =~ ^[0-9]{4}$ ]]; then
  echo "year must have 4 digits, got $YEAR" >&2
  exit 2
fi
: "${PY:?set PY to the python of the project environment}"
: "${MODEL_DIR:?set MODEL_DIR to the folder with the models-v2 files}"
export MODEL_DIR
cd "$(dirname "$0")/.."  # the stage scripts are given relative to the repository root
DRY_RUN=${DRY_RUN:-0}
case "$DRY_RUN" in
  0) ;;
  1) export WORK_DIR="${WORK_DIR:-$PWD/work-dry}" ;;  # never the folder of a real run
  *) echo "DRY_RUN must be 0 or 1, got $DRY_RUN" >&2; exit 2 ;;
esac
# the Dec-Jan season of YEAR ends on 31 Jan, so its real run can only start in February (a dry run uses no images)
if [ "$DRY_RUN" = 0 ] && [ "$(date -u +%Y%m%d)" -lt "${YEAR}0201" ]; then
  echo "the season dj$YEAR is not over yet (runs from 1 Feb $YEAR)" >&2
  exit 2
fi
AFTER="dj$YEAR"
# the region needs its tag name (slug) in configs/aois.yaml; the slug is not the AOI name (the 10 km hasdeo has none)
"$PY" -c "import sys; from defmon.annual import slug
try: slug(sys.argv[1])
except ValueError as e: sys.exit(f'stop: {e}')" "$AOI"
echo "=== annual run $AOI $AFTER$([ "$DRY_RUN" = 1 ] && echo ' (dry run, synthetic inputs)'), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
WORK="$("$PY" -c "from defmon.annual import work_dir; print(work_dir('$AOI', '$AFTER'))")"
if [ "$DRY_RUN" = 0 ] && [ -e "$WORK/dry_run.json" ]; then
  echo "stop: $WORK holds a dry run (dry_run.json): use another WORK_DIR" >&2
  exit 1
fi
json_field() {  # json_field <file> <key>: one top-level value of a JSON file
  "$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"
}

if [ "$DRY_RUN" = 1 ]; then
  echo "=== stage 0: synthetic estimate and before composite (dry run, no network), item check"
  "$PY" scripts/data/make_dry_inputs.py "$AOI" "$AFTER"
else
  echo "=== stage 0: download estimate, before season, item check (metadata only)"
  "$PY" scripts/data/estimate_download.py "$AOI" "$AFTER"
  "$PY" scripts/data/get_before_composite.py "$AOI" "$AFTER" --choose-only
fi
BEFORE="$(json_field "$WORK/before_choice.json" season)"
echo "before season $BEFORE"
"$PY" scripts/data/quality_gate.py "$AOI" "$BEFORE" "$AFTER" --items-only
STATUS="$(json_field "$WORK/gate.json" status)"
case "$STATUS" in
  ITEMS_OK)
    echo "=== stage 1: before composite (published), after composite (new)"
    "$PY" scripts/data/get_before_composite.py "$AOI" "$AFTER"
    if [ "$DRY_RUN" = 1 ]; then
      "$PY" scripts/data/make_dry_inputs.py "$AOI" "$AFTER" --after-composite
    else
      "$PY" scripts/data/fetch_composite.py "$AOI" "$AFTER" --no-preview
    fi

    echo "=== stage 2: data-quality gate"
    "$PY" scripts/data/quality_gate.py "$AOI" "$BEFORE" "$AFTER"
    STATUS="$(json_field "$WORK/gate.json" status)"
    ;;
  INSUFFICIENT_DATA)
    echo "too few items: stages 1-2 skipped, nothing downloaded"
    ;;
  *)
    echo "unexpected gate status after the item check: $STATUS" >&2
    exit 1
    ;;
esac

case "$STATUS" in
  PASS)
    echo "=== stage 3: forest probability, both seasons (CPU, released models)"
    "$PY" scripts/predict/predict_pair.py "$AOI" "$BEFORE" "$AFTER"

    echo "=== stage 4: change map"
    "$PY" scripts/predict/make_yearly_change.py "$AOI" "$BEFORE" "$AFTER"

    echo "=== stage 4b: shared U-Net + LightGBM layer (Hasdeo from Dec 2026-Jan 2027, else nothing)"
    "$PY" scripts/predict/make_shared_change.py "$AOI" "$BEFORE" "$AFTER"

    echo "=== stage 5: patch polygons and chips"
    "$PY" scripts/predict/make_patches.py "$AOI" "$BEFORE" "$AFTER"
    ;;
  INSUFFICIENT_DATA)
    echo "insufficient data: stages 3-5 skipped, no maps this year"
    ;;
  *)
    echo "unexpected gate status: $STATUS" >&2
    exit 1
    ;;
esac

echo "=== stage 6: drift report and release folder"
"$PY" scripts/data/drift_report.py "$AOI" "$BEFORE" "$AFTER"
"$PY" scripts/data/make_release.py "$AOI" "$BEFORE" "$AFTER"
echo "=== done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
