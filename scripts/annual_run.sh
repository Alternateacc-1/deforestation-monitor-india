#!/usr/bin/env bash
# One yearly run for one region: the Dec-Jan season of <year> against the one a year before.
# Usage: PY=<python of the project environment> MODEL_DIR=<folder with the models-v2 files> \
#        bash scripts/annual_run.sh <aoi> <year>
# Runs from the repository root whatever the current folder (PY and MODEL_DIR: absolute paths). Every stage writes into WORK_DIR/<aoi>/<year>/ (default work/) and skips itself when
# its inputs have not changed, so a failed run can be started again. The log shows status lines, file names and
# hashes only; areas and counts are in the files.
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
# the Dec-Jan season of YEAR ends on 31 Jan, so its run can only start in February
if [ "$(date -u +%Y%m%d)" -lt "${YEAR}0201" ]; then
  echo "the season dj$YEAR is not over yet (runs from 1 Feb $YEAR)" >&2
  exit 2
fi
BEFORE="dj$((YEAR - 1))"
AFTER="dj$YEAR"
echo "=== annual run $AOI $BEFORE -> $AFTER, $(date -u +%Y-%m-%dT%H:%M:%SZ)"

echo "=== stage 0: download estimate"
"$PY" scripts/data/estimate_download.py "$AOI" "$AFTER"

echo "=== stage 1: before composite (published), after composite (new)"
"$PY" scripts/data/get_before_composite.py "$AOI" "$BEFORE" "$AFTER"
"$PY" scripts/data/fetch_composite.py "$AOI" "$AFTER" --no-preview

echo "=== stage 2: data-quality gate"
# placeholder: the gate is not built yet; the run records NOT_CHECKED and nothing may be published from it
WORK="$("$PY" -c "from defmon.annual import work_dir; print(work_dir('$AOI', '$AFTER'))")"
echo '{"status": "NOT_CHECKED"}' > "$WORK/gate.json"
echo "gate: NOT_CHECKED (not built yet)"

echo "=== stage 3: forest probability, both seasons (CPU, released models)"
"$PY" scripts/predict/predict_pair.py "$AOI" "$BEFORE" "$AFTER"

echo "=== stage 4: change map"
"$PY" scripts/predict/make_yearly_change.py "$AOI" "$BEFORE" "$AFTER"

echo "=== stage 5: patch polygons and chips"
"$PY" scripts/predict/make_patches.py "$AOI" "$BEFORE" "$AFTER"

echo "=== stage 6: release folder"
"$PY" scripts/data/make_release.py "$AOI" "$BEFORE" "$AFTER"
echo "=== done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
