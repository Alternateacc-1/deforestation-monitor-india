# Reproducing the results

The yearly releases first, then Phase 1 (models, maps and scores).

## Check the first yearly map

The commands need bash (Git Bash on Windows); on macOS use `shasum -a 256 --check` in place of `sha256sum --check`.

```bash
base=https://github.com/Alternateacc-1/deforestation-monitor-india/releases/download/audit-2026-hasdeo
curl -fsSL -O "$base/SHA256SUMS"
for name in hasdeo_large_dj2025_dj2026_change.tif hasdeo_large_dj2025_dj2026_patches.geojson; do
  curl -fsSL -O "$base/$name"
done
grep -E ' hasdeo_large_dj2025_dj2026_(change\.tif|patches\.geojson)$' SHA256SUMS | sha256sum --check --strict
```

## Run the tests

About 10 minutes, CPU only.

Python 3.12. Install PyTorch first, then this package:

```sh
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,train]"   # add ",ee" for the Dynamic World export
pytest
```

Every test should pass; the ones that need local data files are skipped. Training used the CUDA 12.8 build of
PyTorch (`--index-url https://download.pytorch.org/whl/cu128`); exact versions: see Phase 1 below.

## Check a release

Every file of a yearly release `audit-<year>-<region>` is listed in its `SHA256SUMS` (the run log `run.log` is an
extra file outside that list). No account or token is needed:

```bash
tag=audit-<year>-hasdeo   # the release to check
base=https://github.com/Alternateacc-1/deforestation-monitor-india/releases/download/$tag
mkdir "$tag" && cd "$tag"
curl -fsSL -O "$base/SHA256SUMS"
for name in $(awk '{print $2}' SHA256SUMS); do curl -fsSL -O "$base/$name"; done
sha256sum --check --strict SHA256SUMS
```

`run_manifest.json` in the release records the code commit, the Docker image digest, the before and after seasons,
the gate status and the run that made it.

## Open a missing audit issue

If a yearly run published its release but failed before opening its issue, the failure issue says so. Open it by
hand (needs a GitHub sign-in with rights to open issues), after checking that no issue with this title exists:

```bash
year=2027; tag=audit-$year-hasdeo   # the published release
repo=Alternateacc-1/deforestation-monitor-india
gh release download "$tag" --repo "$repo" --pattern summary.md --pattern SHA256SUMS --dir "$tag-issue"
(cd "$tag-issue" && grep ' summary.md$' SHA256SUMS | sha256sum --check --strict)
{ cat "$tag-issue/summary.md"; echo; echo "Release: https://github.com/$repo/releases/tag/$tag"; } > issue.md
gh issue create --repo "$repo" --title "Annual transparency audit $year ($tag)" --body-file issue.md
```

## Run a year again

From a fresh clone, on Linux with Docker. The image is the one in `docker/IMAGE`, by digest; the models are the
`models-v2` release files, checked against `models/models-v2.sha256`.

```bash
git clone https://github.com/Alternateacc-1/deforestation-monitor-india.git
cd deforestation-monitor-india
git checkout <commit from run_manifest.json>
image=$(cat docker/IMAGE)
docker pull "$image"

mkdir -p ../models-v2 ../work
base=https://github.com/Alternateacc-1/deforestation-monitor-india/releases/download/models-v2
for name in $(awk '{print $2}' models/models-v2.sha256); do
  curl -fsSL --output "../models-v2/$name" "$base/$name"
done
(cd ../models-v2 && sha256sum --check --strict ../deforestation-monitor-india/models/models-v2.sha256)
dirty=false   # recorded in the manifest: true if tracked files differ from the commit
[ -z "$(git status --porcelain --untracked-files=no)" ] || dirty=true

docker run --rm --user "$(id -u):$(id -g)" --env HOME=/tmp \
  --volume "$PWD:/work:ro" --volume "$(realpath ../models-v2):/models:ro" --volume "$(realpath ../work):/out" \
  --env PY=python --env MODEL_DIR=/models --env WORK_DIR=/out \
  --env DEFMON_IMAGE="$image" --env DEFMON_GIT_COMMIT="$(git rev-parse HEAD)" --env DEFMON_GIT_DIRTY="$dirty" \
  "$image" bash scripts/annual_run.sh hasdeo_large <year>
```

The release folder is `../work/hasdeo_large/<year>/release/`. The season of a year can only be run from 1 February of
that year. A dry run (`--env DRY_RUN=1`, synthetic inputs) can be run before; give it its own folder in place of
`../work`, since a real run stops in a folder that holds a dry run.

Limits:

- The run makes a fresh search of the Sentinel-2 catalog. If items were added, removed or reprocessed since the
  release, the after composite can differ. The before composite is taken from the earlier release and checked by its
  sha256.
- The files are not expected to be equal byte for byte: compare the maps within the CPU parity tolerances in
  `docs/PREREGISTRATION.md`. The shared layer (Hasdeo from Dec 2026-Jan 2027) also depends on LightGBM, whose
  scores are checked against the parity fixtures within the LightGBM tolerance during the run (they are not
  released); compare the shared map pixel by pixel, like the other change maps.

## Run a year on Windows without Docker

The same stages run on a Windows laptop in Git Bash, with a Python 3.12 environment holding the pins of
`requirements-laptop-phase2.lock.txt` (release `models-v2`; torch 2.15.0+cu132) plus `jsonschema` and its
three dependencies at the versions in `requirements-linux.lock.txt`. The package is not installed into that
environment, so `PYTHONPATH` points at `src/`; `DEFMON_ROOT` stays unset. Run from a checkout of the commit with no
change to tracked files (git is present, so the manifest records the commit and the dirty flag itself). The work
folders lie outside the repository.

```bash
py=<environment>/Scripts/python.exe
models=<folder with the models-v2 files, checked against models/models-v2.sha256 as above>
work=<work folder>
export PYTHONPATH="$PWD/src"
unset DEFMON_ROOT
# the older composite from composites-v1, under its released name (its sha256 is checked by the run)
mkdir -p "$work/hasdeo_large/<year>/inputs"
cp <composites-v1 file> "$work/hasdeo_large/<year>/inputs/"
# metadata only: the items and the download estimate; the run below reuses this estimate.json
WORK_DIR="$work" "$py" scripts/data/estimate_download.py hasdeo_large dj<year>
PY="$py" MODEL_DIR="$models" WORK_DIR="$work" DRY_RUN=0 bash scripts/annual_run.sh hasdeo_large <year>
```

Forest scores on the GPU (for a comparison only; published maps are always made on the CPU), in a second work
folder that holds a copy of the pair and both composites:

```bash
gpu=<second work folder>
mkdir -p "$gpu/hasdeo_large/<year>"
cp "$work/hasdeo_large/<year>/"{pair.json,hasdeo_large_dj<year-1>_composite.tif,hasdeo_large_dj<year>_composite.tif} \
  "$gpu/hasdeo_large/<year>/"
MODEL_DIR="$models" WORK_DIR="$gpu" "$py" scripts/predict/predict_pair.py hasdeo_large dj<year-1> dj<year> --device cuda
```

## Dry run

A dry run uses synthetic inputs instead of the catalog search and the download; every other stage (gate, maps,
patches, drift, release folder) is the real one. Its files say so (`dry_run.json`, `"dry_run": true` in the manifest
and a first line in the summary). In the command above, add `--env DRY_RUN=1` and mount an empty folder of its own
(e.g. `../work-dry`) at `/out`, because a real run stops in a folder that holds a dry run. Nothing is downloaded
except the models.

The `annual` workflow has a mode `dry` for the same run on GitHub. It is built to make a release `dryrun-<run id>`,
upload every file and the run log, publish it and then delete it with its tag. The site builder skips dry-run and
pilot releases.

## Phase 1

Imagery comes from the AWS Earth Search STAC API (`sentinel-2-c1-l2a`, no account needed). The Dynamic World export
needs Google Earth Engine (`earthengine authenticate` and `EE_PROJECT` set to your cloud project id). The Phase 1
composites are published in the release `composites-v1` (sha256 in `models/composites-v1.sha256`); download them into
`data/`. To rebuild one instead, run `estimate_download.py` first (metadata only; one hasdeo_large season is about
0.8-1 GB): `fetch_composite.py` refuses to start without its estimate and stops at 125% of it + 20 MB. Both use
season keys (`dj2023` = Dec 2022 - Jan 2023 = `t1`, `dj2025` = `t2`) and write into `work/<aoi>/<year>/`; copy the
result to the Phase 1 name, e.g. `data/hasdeo_large_t1_composite.tif`. Earth Engine and Hansen downloads come
without published checksums; the md5 of every data file is in `docs/manifest_*.json`, so compare against those.

The exact versions behind the reported numbers (Windows, CUDA 12.8) are the file `phase1-windows-environment.txt` in
the release `models-v2`, kept unchanged as the Phase 1 record (sha256 in `models/models-v2.sha256`); Linux uses the
same pins in `requirements-cpu.txt`, except torch 2.15.0 and a few security fixes (listed in `scripts/check_locks.py`,
which downloads that file and compares). Scripts find the repository root from the current folder (the nearest
`pyproject.toml`), so run them from inside the repository, or set `DEFMON_ROOT`.

```sh
# data, per AOI: hasdeo_large (training), singrauli (test) and hasdeo (the 10 km box of the label checks);
# composites and Dynamic World for both seasons, t1 and t2
python scripts/data/estimate_download.py hasdeo_large dj2023
python scripts/data/fetch_composite.py hasdeo_large dj2023   # then copy to data/hasdeo_large_t1_composite.tif
python scripts/data/fetch_reference.py hasdeo_large
python scripts/data/export_dynamic_world.py t1 hasdeo_large
python scripts/data/build_labels.py hasdeo_large
python scripts/data/build_labels.py hasdeo_large --rule v1   # first-rule labels: hasdeo_large and hasdeo only

# splits, models, baselines (Hasdeo)
python scripts/train/make_splits.py
python scripts/train/make_cv_folds.py
sh scripts/train/train_strip_unets.sh
python scripts/train/train_unet.py cv0 0        # cv0 .. cv3
python scripts/train/train_unet.py all 0        # released model, seeds 0 1 2
python scripts/train/fit_ndvi_threshold.py
python scripts/train/train_lightgbm.py
python scripts/train/fit_deployed_baselines.py
python scripts/evaluate/report_strip_cv.py
python scripts/data/make_manifest.py hasdeo_large   # after training: it also hashes splits and models

# maps
bash scripts/predict/predict_singrauli_maps.sh
python scripts/predict/make_change_map.py

# scores (keys and answers from reference/)
python scripts/evaluate/score_label_check.py            # hand check of the labels, self-agreement
python scripts/evaluate/score_label_rule_check.py       # check of the stricter label rule
python scripts/evaluate/score_oof_maps.py
python scripts/evaluate/score_forest_points.py singrauli reference/singrauli_t2_refpoints_merged.csv
python scripts/evaluate/score_change_points.py reference/hasdeo_large_change_refpoints_to_label_labelled.csv
python scripts/evaluate/compare_hansen.py hasdeo_large
```

The `sample_*.py` scripts draw the reference points and `make_labelling_page.py` builds the labelling page. The
`docs/manifest_*.json` files record the commit the data were made at (an earlier history, not this repository's);
the file hashes in them are what verify the data. Imagery, labels, composites and
model weights are not in git. The released models are the release `models-v2` (`MODEL_CARD.md`) and the Phase 1
composites the release `composites-v1` (`docs/DATASHEET.md`); their sha256 are in `models/`. `predict_map.py` uses
the released models from `MODEL_DIR` (default `outputs/models`) and stops if a hash does not match;
`predict_singrauli_maps.sh` passes `--phase1` to use the models trained by the commands above instead.
