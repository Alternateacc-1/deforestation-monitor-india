# Deforestation Monitor India

[![tests](https://github.com/Alternateacc-1/deforestation-monitor-india/actions/workflows/tests.yml/badge.svg)](https://github.com/Alternateacc-1/deforestation-monitor-india/actions/workflows/tests.yml)
[![licence: MIT code, CC BY 4.0 outputs](https://img.shields.io/badge/licence-MIT%20code%2C%20CC%20BY%204.0%20outputs-blue)](LICENSE-outputs.md)

**A forest map that looked almost perfect, until I checked it by hand.**

**[See the map and the hand check on the project site](https://alternateacc-1.github.io/deforestation-monitor-india/)**

I trained a model to map the forest of Hasdeo Arand, in central India, from free Sentinel-2 satellite pictures.
Against held-out labels made automatically from other maps, it scored 0.9989 out of 1. Against points I labelled by
hand, its estimated accuracy was 77.0% in Hasdeo and 86.2% in a second region, Singrauli: not detectably better than
a simple greenness rule.

![The same 4 x 4 km of Hasdeo Arand in winter 2024-25 and winter 2025-26, natural colour, with the detected canopy change outlined in yellow](docs/img/hero.jpg)

*A crop chosen to show change, not representative of the whole area. Yellow: the change the model's map detected
(patches of at least 1 ha, release `audit-2026-hasdeo`), not confirmed loss; how often it is loss is in Key findings.
Contains modified Copernicus Sentinel data 2024-2026.*

**What I built.** A pipeline that is scheduled for 10 February each year. It checks the satellite pictures of the
winter just ended and, if they pass, maps detected canopy change in Hasdeo; every run publishes its checks, and the
map when there is one, as a GitHub release. The first yearly map is published as
[`audit-2026-hasdeo`](https://github.com/Alternateacc-1/deforestation-monitor-india/releases/tag/audit-2026-hasdeo). The change rule and the
checking plan were committed before the first yearly map was made.

## What it does

- Maps forest / non-forest at 10 m for two coal-belt forests in central India: Hasdeo Arand (training region) and
  Singrauli (held-out test region), with a U-Net, LightGBM and a single NDVI threshold for comparison.
- Each rule in `docs/PREREGISTRATION.md` was written down, with its date, before the result it governs was computed
  or looked at; any later change is stated there. Accuracy is measured on hand-labelled reference points. Change is
  reported as "detected canopy change with stated uncertainty"; nothing here is a claim about legality or about who
  caused it.

## Key findings

- **Near-perfect scores on automatic labels did not carry over to people.** The U-Net reaches 0.9989 mIoU on
  held-out automatic labels, but 77.0% (Hasdeo) and 86.2% (Singrauli) overall accuracy on hand-labelled points,
  with no detectable difference from a single NDVI threshold.
- **The Phase 1 change map shows more than the estimated loss.** For Hasdeo, Dec 2022-Jan 2023 to Dec 2024-Jan 2025, the
  hand-labelled points give an estimated forest loss of 127.3 ha (95% CI 81.1-173.5), against 236.5 ha mapped
  (sample-based; see Limitations).
- **Two change maps, two accuracies, not a before and after.** Of the area each map marks as change, an estimated
  53.8% (Phase 1: a 2-year map of out-of-fold models, likely optimistic) and 93.5% (the first yearly map: 1 year,
  released models, in-sample because its before season was a training season) was forest loss on hand-labelled
  points.
- **Change that two different models both show was more often loss.** On the first yearly map it was loss at 19 of
  19 decided points, against 7 of 10 where only the U-Net shows change; a pre-registered test supported this, so
  the Hasdeo releases add a "both models" layer from 2027.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/evaluation_gap_dark.png">
  <img alt="Estimated overall accuracy against hand-labelled points with 1 SE: Hasdeo U-Net 77.0% (SE 4.8), LightGBM 79.7% (SE 4.8), NDVI threshold 79.7% (SE 4.8); Singrauli U-Net 86.2% (SE 4.1), LightGBM 87.1% (SE 4.0), NDVI threshold 83.0% (SE 4.7). The three methods overlap in both regions." src="docs/img/evaluation_gap.png">
</picture>

All numbers with their sources and every caveat: [docs/RESULTS.md](docs/RESULTS.md).

## Built with

| part of the project | tool | file that shows it |
|---|---|---|
| forest model | PyTorch U-Net | [`scripts/train/train_unet.py`](scripts/train/train_unet.py) |
| comparison models | LightGBM, NDVI threshold | [`scripts/train/train_lightgbm.py`](scripts/train/train_lightgbm.py), [`fit_ndvi_threshold.py`](scripts/train/fit_ndvi_threshold.py) |
| testing on unseen ground | spatial block cross-validation | [`scripts/train/make_cv_folds.py`](scripts/train/make_cv_folds.py) |
| satellite data | Sentinel-2 through STAC | [`scripts/data/fetch_composite.py`](scripts/data/fetch_composite.py) |
| accuracy on hand labels | stratified samples, Stehman (2014) estimates | [`src/defmon/estimators.py`](src/defmon/estimators.py) |
| rules before results | dated pre-registration | [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) |
| the yearly run | GitHub Actions | [`.github/workflows/annual.yml`](.github/workflows/annual.yml) |
| the same software everywhere | Docker image pinned by digest | [`docker/IMAGE`](docker/IMAGE) |
| which model made which result | sha256-checked releases, model registry | [`models/registry.json`](models/registry.json), [`release-check.yml`](.github/workflows/release-check.yml) |
| tests on every change | pytest in GitHub Actions | [`.github/workflows/tests.yml`](.github/workflows/tests.yml) |

## How a yearly run works

```mermaid
flowchart LR
  A["10 Feb: annual workflow"] --> B["Dec-Jan Sentinel-2 composite"]
  B --> C{"data-quality gate"}
  C -- "PASS" --> D["U-Net forest maps (CPU)"]
  D --> E["1 ha change map"]
  E --> F["shared layer (Hasdeo, from 2027)"]
  F --> G["release audit-year-hasdeo"]
  C -- "INSUFFICIENT_DATA" --> G
  C -- "ERROR" --> X["run stops, failure issue"]
  G --> H["audit issue"]
  G --> I["site"]
```

Each run compares the Dec-Jan season that just ended with the last published one and publishes the maps, the
checks and fixed statements as an "annual transparency audit" release with an issue.

<details>
<summary>More on the run</summary>

Every year on 10 February the `annual` workflow builds a cloud-masked median composite of the Dec-Jan season that
just ended and checks it with a data-quality gate (`configs/quality.yaml`). It then compares the new season with the
last published one: a pixel is detected change when its forest score goes from >= 0.75 to <= 0.25, followed by a
3 x 3 opening and a 1 ha minimum patch size. All files go into a GitHub release `audit-<year>-hasdeo` with sha256
sums and a run manifest (code commit, Docker image digest); a release with maps also has a STAC catalog. An issue
carries the summary, and the site lists the releases.

- Gate outcomes: PASS makes the maps; INSUFFICIENT_DATA still publishes a release, with the gate and drift reports
  only, and the next run compares with the last published composite, so its interval is longer than one year; ERROR
  stops the run with a failure issue.
- Every release has a drift report against the training data and fixed statements (their texts are in
  `docs/PREREGISTRATION.md`; the code fills in the numbers). A release with maps also has a 0.5 ha sensitivity map
  and the change patches.
- The shared layer (Hasdeo, from Dec 2026-Jan 2027): pixels where the U-Net and the LightGBM 1 ha change maps both
  show change. LightGBM is checked against fixed test outputs in every run that makes the
  layer; its own change map is not released.
- Modes: `dry` (synthetic inputs, its release is deleted after the run), `pilot` (a draft release only) and `audit`.
- A published year is never overwritten: by the rules, a re-run needs a dated reason and would become `-r2`, `-r3`.
- From Dec 2027-Jan 2028, the Hasdeo pilot and audit runs stop before any download until the lines for the 2027
  re-test (see Future work) are in the code.

</details>

## Try it

**Look at a map (no install).** Download the change map and the patches from the release
[`audit-2026-hasdeo`](https://github.com/Alternateacc-1/deforestation-monitor-india/releases/tag/audit-2026-hasdeo),
check them and open both in QGIS. In the change map 1 = detected change, 0 = no change detected, 255 = no data.

<details>
<summary>Download and check commands</summary>

The commands need bash (Git Bash on Windows); on macOS use `shasum -a 256 --check` in place of `sha256sum --check`.

```bash
base=https://github.com/Alternateacc-1/deforestation-monitor-india/releases/download/audit-2026-hasdeo
curl -fsSL -O "$base/SHA256SUMS"
for name in hasdeo_large_dj2025_dj2026_change.tif hasdeo_large_dj2025_dj2026_patches.geojson; do
  curl -fsSL -O "$base/$name"
done
grep -E ' hasdeo_large_dj2025_dj2026_(change\.tif|patches\.geojson)$' SHA256SUMS | sha256sum --check --strict
```

</details>

<details>
<summary>Run the tests (about 10 minutes, CPU only)</summary>

 Python 3.12. Install PyTorch first, then this package:

```sh
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,train]"   # add ",ee" for the Dynamic World export
pytest
```

Every test should pass; the ones that need local data files are skipped. Training used the CUDA 12.8 build of
PyTorch (`--index-url https://download.pytorch.org/whl/cu128`); exact versions: `docs/REPRODUCE.md`.

</details>

**Reproduce a release or Phase 1:** [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Where to look

1. [`docs/RESULTS.md`](docs/RESULTS.md) - every result with its source and caveats.
2. [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) - the rules, dated, and the deviations.
3. [`MODEL_CARD.md`](MODEL_CARD.md) - the models, their training data and which accuracy is measured for which files.
4. [`models/`](models/README.md) - the model registry: which model, map and files are behind each result.
5. [`scripts/annual_run.sh`](scripts/annual_run.sh) - one yearly run, stage by stage (called by
   `.github/workflows/annual.yml`).
6. [`reference/`](reference/README.md) - the hand labels and the scored output behind every accuracy.

The public history of this repository starts on 9 Dec 2026. Earlier work is recorded in a private development log;
the dated rules from it are in `docs/PREREGISTRATION.md`.

## How I worked

The questions, data choices, evaluation design and every pre-registered rule are mine, and I labelled all reference
points. The implementation was AI-assisted; I reviewed and tested each change.

## Future work

<details>
<summary>Three planned studies</summary>

- Validation of the published Dec 2025-Jan 2026 -> Dec 2026-Jan 2027 map and a re-test of the shared layer on it,
  pre-registered before any image of that season was downloaded (labels due by 30 June 2027).
- Interval study: chained 1-year against 2-year change maps on the Phase 1 points, fixed before the Dec 2023-Jan 2024
  composite is downloaded; not run yet.
- Singrauli in the yearly run: its change layer needs its own change rule, wording and a little-change fallback
  first and will be labelled "not validated".

</details>

## Limitations

- One labeller for all reference points, who knew the hypotheses being tested, using undated Esri World Imagery
  (viewed only, never redistributed) and the Sentinel-2 chips.
- Accuracy is measured only for the maps and regions named in each result; other yearly maps: not measured. The
  first yearly map's before season was a training season, so that map is in-sample.
- Mapped areas are not loss estimates, and no loss interval allows for loss the map missed.
- The automatic labels cover only pixels where both label sources are confident, so mixed and edge pixels were never
  seen in training.

<details>
<summary>Repository map</summary>

- `src/defmon/` shared code (seasons, change rule, prediction, metrics, estimators, validation); `tests/` pytest.
- `scripts/data/`, `scripts/train/`, `scripts/predict/`, `scripts/evaluate/` - composites, gate, drift and release
  files; training; forest, change and shared maps; sampling, labelling page and scoring. `scripts/annual_run.sh` one
  yearly run, `scripts/site/` the site builder and the README figures, `scripts/check_locks.py` the Linux pins
  against the Phase 1 ones.
- `configs/` regions and gate thresholds; `reference/` hand labels and score output (`reference/README.md`);
  `models/` sha256 lists of the releases `models-v2` and `composites-v1`.
- `docker/` the image (`IMAGE` is the digest the runs use); `scripts/setup.sh`, `requirements-cpu.txt` and
  `requirements-linux.lock.txt` the same pins for a Linux virtual environment; `site/` the site page;
  `.github/workflows/` the `annual`, `tests`, `image`, `pages` and `release-check` workflows.
- `docs/` - `RESULTS.md`, `PREREGISTRATION.md`, `REPRODUCE.md`, `DATASHEET.md` (release `composites-v1`),
  `manifest_*.json` (hashes of the Phase 1 data files), `metrics_strip_cv_v2.csv` (strip and block-CV scores on
  automatic labels), `img/` (the figures). Root: `MODEL_CARD.md`,
  `CHANGELOG.md`, `CITATION.cff`, `DATA_ATTRIBUTION.md`, `LICENSE`, `LICENSE-outputs.md`.

</details>

## Data attribution and licence

Data sources and credit lines are in `DATA_ATTRIBUTION.md`; contains modified Copernicus Sentinel data. Code: MIT
(`LICENSE`). Maps, polygons and other outputs of this project: CC BY 4.0, with those credit lines
(`LICENSE-outputs.md`). To cite this work, see `CITATION.cff`.
