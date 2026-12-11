# Reproducing a yearly release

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
