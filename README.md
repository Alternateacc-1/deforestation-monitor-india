# Deforestation Monitor India

[![tests](https://github.com/Alternateacc-1/deforestation-monitor-india/actions/workflows/tests.yml/badge.svg)](https://github.com/Alternateacc-1/deforestation-monitor-india/actions/workflows/tests.yml)
[![licence: MIT code, CC BY 4.0 outputs](https://img.shields.io/badge/licence-MIT%20code%2C%20CC%20BY%204.0%20outputs-blue)](LICENSE-outputs.md)

Forest maps from free Sentinel-2 imagery for two coal-belt forests in central India and a yearly canopy-change map
for one of them, published with rules fixed in advance and the accuracy measured so far.

The forests are Hasdeo Arand (training region, mapped every year) and Singrauli (held-out test region). Change is
reported as "detected canopy change with stated uncertainty"; nothing here is a claim about legality or about who
caused it. This is a student project with one labeller. Phase 1 trained and evaluated the models; Phase 2 runs them
once a year for Hasdeo on GitHub Actions and publishes each result as an "annual transparency audit" release with
an issue.

## Key results

Phase 1: near-perfect agreement with automatic labels did not carry over to hand-labelled points (overall accuracy
77.0% in Hasdeo, 86.2% in Singrauli). First yearly map: user's accuracy 93.5%, with the caveats below the table.

| what was measured | result | source |
|---|---|---|
| U-Net mIoU on held-out automatic labels (block CV, out-of-fold) | 0.9989 | `scripts/evaluate/report_strip_cv.py` (printed; no output file is committed) |
| Overall accuracy vs hand-labelled points, U-Net / LightGBM / NDVI threshold: Hasdeo 2024-25 (out-of-fold), Singrauli 2024-25 (held out) | Hasdeo 77.0 / 79.7 / 79.7% (SE 4.8 each); Singrauli 86.2 / 87.1 / 83.0% (SE 4.1 / 4.0 / 4.7) | `MODEL_CARD.md` |
| Phase 1 change map, Hasdeo Dec 2022-Jan 2023 -> Dec 2024-Jan 2025 (2-year interval, out-of-fold models) | user's accuracy 53.8% (14 / 26, 95% CI 34.3-73.4); forest-loss area 127.3 ha (95% CI 81.1-173.5) vs 236.5 ha mapped | `MODEL_CARD.md` |
| First yearly map, Hasdeo Dec 2024-Jan 2025 -> Dec 2025-Jan 2026 (1-year interval, released models) | user's accuracy 93.5% (95% CI 87.1-100.0; undecided = loss 96.8%, = not loss 82.1%); estimated loss 180.1 ha (95% CI 167.7-192.5) against 192.6 ha mapped | [score file](reference/hasdeo_large_dj2025_dj2026_9b_draw1_score.txt) |
| Same map: is change that both models show more often loss? | 19 of 19 decided points loss where both models map change (95% Wilson 83.2-100.0), against 7 of 10 where only the U-Net does (95% Wilson 39.7-89.2; 10 of its 20 points undecided); Fisher one-sided p = 0.0328; counting the undecided points against the test, p = 0.3025 | [score file](reference/hasdeo_large_dj2025_dj2026_9b_draw1_score.txt) |

Terms: user's accuracy = the share of mapped change that the hand-labelled points show as forest loss; out-of-fold =
made by a model that never saw that area; undecided = a point where an "unsure" answer leaves loss open.

How to read these rows:

- The first two rows are the Phase 1 finding: near-perfect agreement with automatic labels does not carry over to
  human reference points, where the U-Net shows no detectable difference from a single NDVI threshold (differences
  below about 10 points are unlikely to be detected with these samples).
- Each row measures a different map, so the rows are not a trend. The 53.8% (likely optimistic) is a 2-year map of
  out-of-fold models; the 93.5% is one 1-year map of the released models. For that map "the before season was a
  training season, so that map is in-sample"; maps of new seasons are "out-of-sample in time only". Each accuracy is
  measured for the named map only.
- One labeller labelled every point and knew the hypothesis being tested. Estimates assume undecided points are
  missing at random within a stratum. Counting the undecided points as loss / not loss gives very wide loss-area
  bounds (in the score file).
- No loss was found among the 27 decided points outside mapped change of the first yearly map (in Phase 1, omission
  was not measurable). So the loss-area intervals make no allowance for missed loss; this does not show there is
  none.
- The last row tests a pattern first noticed in Phase 1 after the scores were seen (13 / 13 against 1 / 13). The 2026
  test was pre-registered and used new points, but the same region and the same labeller. Its verdict, "supported",
  is a test result, not a measured accuracy of the shared layer.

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

Every year on 10 February the `annual` workflow builds a cloud-masked median composite of the Dec-Jan season that
just ended and checks it with a data-quality gate (`configs/quality.yaml`). It then compares the new season with the
last published one: a pixel is detected change when its forest score goes from >= 0.75 to <= 0.25, followed by a
3 x 3 opening and a 1 ha minimum patch size. All files go into a GitHub release `audit-<year>-hasdeo` with sha256
sums and a run manifest (code commit, Docker image digest); a release with maps also has a STAC catalog. An issue
carries the summary, and the site lists the releases.

<details>
<summary>More on the run</summary>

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

## Pre-registration

The rules behind each result were written down, with a date, before that result was computed or looked at: samples,
scoring, gate thresholds, tolerances and the exact sentences each release prints. The release code fills the numbers
into those sentences from the run's own files and, for the validation and shared-layer lines, from the committed
score file (its sha256 is checked). `docs/PREREGISTRATION.md` lists the rules and the deviations, with dates.

## Where to look

1. [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) - the rules, dated, and the deviations.
2. [`MODEL_CARD.md`](MODEL_CARD.md) - the models, their training data and which accuracy is measured for which files.
3. [`scripts/annual_run.sh`](scripts/annual_run.sh) - one yearly run, stage by stage (called by
   `.github/workflows/annual.yml`).
4. [`reference/hasdeo_large_dj2025_dj2026_9b_draw1_score.txt`](reference/hasdeo_large_dj2025_dj2026_9b_draw1_score.txt) - the scored validation of the first yearly map.
5. [`docs/REPRODUCE.md`](docs/REPRODUCE.md) - how to check a release, run a year again or rerun Phase 1.

## Try it

Look at the first yearly map (no install): download the change map and the patches from the release
[`audit-2026-hasdeo`](https://github.com/Alternateacc-1/deforestation-monitor-india/releases/tag/audit-2026-hasdeo),
check them and open both in QGIS. In the change map 1 = detected change, 0 = no change detected, 255 = no data.
The commands need bash (Git Bash on Windows); on macOS use `shasum -a 256 --check` in place of `sha256sum --check`.

```bash
base=https://github.com/Alternateacc-1/deforestation-monitor-india/releases/download/audit-2026-hasdeo
curl -fsSL -O "$base/SHA256SUMS"
for name in hasdeo_large_dj2025_dj2026_change.tif hasdeo_large_dj2025_dj2026_patches.geojson; do
  curl -fsSL -O "$base/$name"
done
grep -E ' hasdeo_large_dj2025_dj2026_(change\.tif|patches\.geojson)$' SHA256SUMS | sha256sum --check --strict
```

Run the tests: Python 3.12. Install PyTorch first (the CUDA 12.8 build was used for training), then this package
(exact versions: `docs/REPRODUCE.md`):

```sh
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,train]"   # add ",ee" for the Dynamic World export
pytest
```

## Future work

- Validation of the published Dec 2025-Jan 2026 -> Dec 2026-Jan 2027 map and a re-test of the shared layer on it,
  pre-registered before any image of that season was downloaded (labels due by 30 June 2027).
- Interval study: chained 1-year against 2-year change maps on the Phase 1 points, fixed before the Dec 2023-Jan 2024
  composite is downloaded; not run yet.
- Singrauli in the yearly run: its change layer needs its own change rule, wording and a little-change fallback
  first and will be labelled "not validated".

## Limitations

- One labeller for all reference points, using undated Esri World Imagery (viewed only, never redistributed) and the
  Sentinel-2 chips.
- Accuracy is measured only for the maps and regions named in each result; other yearly maps: not measured.
- Mapped areas are not loss estimates.
- The automatic labels cover only pixels where both label sources are confident, so mixed and edge pixels were never
  seen in training.

<details>
<summary>All Phase 1 results</summary>

Accuracies are Stehman (2014) estimates on decided reference points (forest / non-forest answers; "unsure" points are
reported separately), with standard errors.

| result | number | script | reference file(s) |
|---|---|---|---|
| U-Net mIoU, honest strip test, labelled pixels (3 seeds) | 0.9992 +- 0.0002 | `scripts/evaluate/report_strip_cv.py` | none (automatic labels) |
| U-Net mIoU, block-CV out-of-fold, labelled pixels | 0.9989 | `scripts/evaluate/report_strip_cv.py` | none (automatic labels) |
| Hasdeo overall accuracy vs hand check, U-Net / LightGBM / NDVI | 77.0 / 79.7 / 79.7% (SE 4.8 each) | `scripts/evaluate/score_oof_maps.py` | `hasdeo_t2_checkpoints_key.csv`, `hasdeo_t2_checkpoints_labelled.csv` |
| Singrauli overall accuracy, U-Net / LightGBM / NDVI | 86.2 / 87.1 / 83.0% (SE 4.1 / 4.0 / 4.7) | `scripts/evaluate/score_forest_points.py` | `singrauli_t2_refpoints_key.csv`, `singrauli_t2_refpoints_strata.json`, `singrauli_t2_refpoints_merged.csv` |
| Hasdeo forest-loss area, Dec 2022-Jan 2023 to Dec 2024-Jan 2025 | 127.3 ha (95% CI 81.1-173.5); the map shows 236.5 ha | `scripts/evaluate/score_change_points.py` | `hasdeo_large_change_refpoints_key.csv`, `hasdeo_large_change_refpoints_strata.json`, `hasdeo_large_change_refpoints_to_label_labelled.csv` |
| User's accuracy of the U-Net change map | 53.8% (14 / 26, 95% CI 34.3-73.4) | `scripts/evaluate/score_change_points.py` | same as above |
| Decided change points that are loss: shared with LightGBM / U-Net only | 13 / 13 and 1 / 13 | `scripts/evaluate/score_change_points.py` (per-point table, change-stratum rows with `lgbm` = 1 / 0) | same as above |
| U-Net change pixels with Hansen loss within 30 m: shared / U-Net only | 93.7% / 6.5% | `scripts/evaluate/compare_hansen.py` | none (Hansen GFC) |
| Labeller self-agreement, 30 hand-check points labelled twice | 21 / 30 (70.0%); 17 / 18 decided both times | `scripts/evaluate/score_label_check.py` | `hasdeo_t2_checkpoints_key.csv`, `hasdeo_t2_checkpoints_labelled.csv`, `hasdeo_t2_recheck_labelled.csv` |

Reference files are in `reference/` (check them with `sha256sum -c SHA256SUMS` inside that folder). The scoring
scripts read the keys and strata from there; `score_forest_points.py` and `score_change_points.py` take the answers
file as an argument, the others read their answers from there too. The old-rule labels that the label checks score
against are rebuilt with `build_labels.py --rule v1` (byte-identical to the md5 in `docs/manifest_hasdeo_large.json`).
The shared-change pattern was noticed after the scores were seen; it was then tested on the first yearly map (see
Key results). The rules fixed before each result are in `docs/PREREGISTRATION.md`.

</details>

<details>
<summary>Repository map</summary>

- `src/defmon/` shared code (seasons, change rule, prediction, metrics, estimators, validation); `tests/` pytest.
- `scripts/data/`, `scripts/train/`, `scripts/predict/`, `scripts/evaluate/` - composites, gate, drift and release
  files; training; forest, change and shared maps; sampling, labelling page and scoring. `scripts/annual_run.sh` one
  yearly run, `scripts/site/` the site builder, `scripts/check_locks.py` the Linux pins against the Phase 1 ones.
- `configs/` regions and gate thresholds; `reference/` hand labels and score output (`reference/README.md`);
  `models/` sha256 lists of the releases `models-v2` and `composites-v1`.
- `docker/` the image (`IMAGE` is the digest the runs use); `setup.sh`, `requirements-cpu.txt` and
  `requirements-linux.lock.txt` the same pins for a Linux virtual environment; `site/` the site page;
  `.github/workflows/` the `annual`, `tests`, `image`, `pages` and `release-check` workflows.
- `docs/` - `PREREGISTRATION.md`, `REPRODUCE.md`, `DATASHEET.md` (release `composites-v1`), `manifest_*.json`
  (hashes of the Phase 1 data files). Root: `MODEL_CARD.md`, `CHANGELOG.md`, `CITATION.cff`,
  `DATA_ATTRIBUTION.md`, `LICENSE`, `LICENSE-outputs.md`, `SECURITY.md`.

</details>

## Data attribution and licence

Data sources and credit lines are in `DATA_ATTRIBUTION.md`; contains modified Copernicus Sentinel data. Code: MIT
(`LICENSE`). Maps, polygons and other outputs of this project: CC BY 4.0, with those credit lines
(`LICENSE-outputs.md`). To cite this work, see `CITATION.cff`.
