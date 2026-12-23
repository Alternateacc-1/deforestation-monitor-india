# How the yearly run works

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

## Future work

- Validation of the published Dec 2025-Jan 2026 -> Dec 2026-Jan 2027 map and a re-test of the shared layer on it,
  pre-registered before any image of that season was downloaded (labels due by 30 June 2027).
- Interval study: chained 1-year against 2-year change maps on the Phase 1 points, fixed before the Dec 2023-Jan 2024
  composite is downloaded; not run yet.
- Singrauli in the yearly run: its change layer needs its own change rule, wording and a little-change fallback
  first and will be labelled "not validated".

## Repository map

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
- `docs/` - `RESULTS.md`, `PREREGISTRATION.md`, `REPRODUCE.md`, `PIPELINE.md`, `DATASHEET.md` (release `composites-v1`),
  `manifest_*.json` (hashes of the Phase 1 data files), `metrics_strip_cv_v2.csv` (strip and block-CV scores on
  automatic labels), `img/` (the figures). Root: `MODEL_CARD.md`,
  `CHANGELOG.md`, `CITATION.cff`, `DATA_ATTRIBUTION.md`, `LICENSE`, `LICENSE-outputs.md`.
