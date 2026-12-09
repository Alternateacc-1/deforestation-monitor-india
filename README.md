# Deforestation Monitor India

Forest / non-forest maps and canopy-change detection from free Sentinel-2 imagery for two coal-belt forests in central
India: Hasdeo Arand (training) and Singrauli (held-out test). Change is reported as "detected canopy change with stated
uncertainty"; nothing here is a claim about legality or about who caused it.

This is a student project with one labeller. The main finding of Phase 1 is an evaluation gap: a U-Net that scores
mIoU 0.999 on held-out automatic labels agrees with human reference points only 77-86% of the time, no better than a
single NDVI threshold.

## Results (Phase 1, v0.1.0)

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
The shared-change pattern was noticed after the scores were seen, so it is a hypothesis to test on new data. The
rules fixed before each result are in `docs/PREREGISTRATION.md`.

## Quickstart

Python 3.12. Install PyTorch first (the CUDA 12.8 build was used for training), then this package:

```sh
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,train]"   # add ",ee" for the Dynamic World export
pytest
```

The exact versions behind the reported numbers (Windows, CUDA 12.8) are the file `phase1-windows-environment.txt` in
the release `models-v2`, kept unchanged as the Phase 1 record (sha256 in `models/models-v2.sha256`); Linux uses the
same pins in `requirements-cpu.txt`, except torch 2.15.0 and a few security fixes (listed in `scripts/check_locks.py`,
which downloads that file and compares). Scripts find the repository root from the current folder (the nearest
`pyproject.toml`), so run them from inside the repository, or set `DEFMON_ROOT`.

## Reproducing Phase 1

Imagery comes from the AWS Earth Search STAC API (`sentinel-2-c1-l2a`, no account needed). The Dynamic World export
needs Google Earth Engine (`earthengine authenticate` and `EE_PROJECT` set to your cloud project id). The Phase 1
composites are published in the release `composites-v1` (sha256 in `models/composites-v1.sha256`); download them into
`data/`. To rebuild one instead, run `estimate_download.py` first (metadata only; one hasdeo_large season is about
0.8-1 GB): `fetch_composite.py` refuses to start without its estimate and stops at 125% of it + 20 MB. Both use
season keys (`dj2023` = Dec 2022 - Jan 2023 = `t1`, `dj2025` = `t2`) and write into `work/<aoi>/<year>/`; copy the
result to the Phase 1 name, e.g. `data/hasdeo_large_t1_composite.tif`. Earth Engine and Hansen downloads come
without published checksums; the md5 of every data file is in `docs/manifest_*.json`, so compare against those.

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
python scripts/train/train_unet.py all 0        # deployed model, seeds 0 1 2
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
`docs/manifest_*.json` files record the development commit the data were made at (from the private development
history, not this repository's); the file hashes in them are what verify the data. Imagery, labels, composites and
model weights are not in git. The deployed models are the release `models-v2` (`MODEL_CARD.md`) and the Phase 1
composites the release `composites-v1` (`docs/DATASHEET.md`); their sha256 are in `models/`. `predict_map.py` uses
the released models from `MODEL_DIR` (default `outputs/models`) and stops if a hash does not match;
`predict_singrauli_maps.sh` passes `--phase1` to use the models trained by the commands above instead.

## Limits

- One labeller for all reference points; the reference view (Esri World Imagery) is undated and was only viewed,
  never redistributed.
- Accuracy is measured only for the season pairs and regions named in each result.
- The automatic labels cover only pixels where both label sources are confident.

## Data attribution and licence

Data sources and credit lines are in `DATA_ATTRIBUTION.md`; contains modified Copernicus Sentinel data. Code: MIT
(`LICENSE`). Maps, polygons and other outputs of this project: CC BY 4.0, with those credit lines
(`LICENSE-outputs.md`). To cite this work, see `CITATION.cff`.
