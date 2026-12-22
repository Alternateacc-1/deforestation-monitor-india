# Model card: models-v2

Forest / non-forest models for 10 m Sentinel-2 dry-season composites, trained on Hasdeo Arand (central India) and
published as the GitHub release `models-v2`. They make the forest maps behind the yearly canopy-change layer.

Every number below names where it comes from: a script in this repository, a file in `reference/`, a release file
or a lock file. `scripts/predict/predict_map.py` checks the model files and `model_stats_v2.json` against
`models/models-v2.sha256` before it loads them, and stops on any mismatch. The registry, `models/registry.json` (shown
in [`models/README.md`](models/README.md)), records the same files with their training data, labels and code, and
which rows of `docs/RESULTS.md` each model is behind.

## Files

| file | what it is |
|---|---|
| `unet_all_seed0_v2.pt`, `unet_all_seed1_v2.pt`, `unet_all_seed2_v2.pt` | U-Net weights (PyTorch state dict), 3 training seeds |
| `lgbm_all_v2.txt` | LightGBM model (text format) |
| `model_stats_v2.json` | per-U-Net band mean / std, band and feature order, index formulas, NDVI threshold, ensemble rule |
| `train_stats_v2.json` | band and index distribution of the training composites, the baseline for drift checks (strict JSON: the 9 inner PSI edges as numbers, the outer edges -inf / +inf stated as text) |
| `parity_fixtures_v2.npz` | 4 fixed input windows and the models' output on them, to check another machine gives the same numbers |
| `requirements-laptop-phase2.lock.txt` | exact package versions of the environment that made the fixtures |
| `phase1-windows-environment.txt` | exact package versions of the environment the models were trained in (the former `requirements.lock.txt` of this repository, unchanged) |
| `SHA256SUMS` | sha256 of all files above |

The two environment files are records of where the models were trained and where the fixtures were made, not
install instructions. `requirements-laptop-phase2.lock.txt` differs from the training environment only in torch /
torchvision and the tooling packages filelock and setuptools, which do not affect model outputs. Linux installs use
`requirements-linux.lock.txt` (see `scripts/setup.sh` and the Docker image).

`model_stats_v2.json` is made by `scripts/train/make_model_stats.py` (numbers copied from the training runs, not
recomputed), `train_stats_v2.json` by `scripts/train/make_train_stats.py` and the fixtures by
`scripts/predict/make_parity_fixtures.py`.

## Models

| model | details | source |
|---|---|---|
| U-Net ensemble (`unet_deployed`) | mean of the forest probabilities of the 3 seeds | `model_stats_v2.json` (`unet.ensemble`), `scripts/predict/predict_map.py` |
| U-Net, each seed | segmentation_models_pytorch `Unet`, resnet34 encoder started from ImageNet weights, 6 input bands (red, green, blue, nir, swir16, swir22), 1 output | `scripts/train/train_unet.py` |
| U-Net training | 256 px tiles, batch 8, 4000 steps, AdamW (learning rate 1e-3, weight decay 1e-4), BCE + Dice loss with unlabelled pixels ignored, flips and 90 degree rotations, fp16 mixed precision | `scripts/train/train_unet.py` |
| U-Net input | per-band (value - mean) / std with the mean / std of the training pixels, then NaN set to 0; whole maps are predicted in 256 px windows at stride 128, overlaps averaged | `model_stats_v2.json`, `src/defmon/predict.py` |
| LightGBM | 9 features: the 6 bands + NDVI, NBR, NDMI; 500 trees, learning rate 0.05, 31 leaves; fitted on a random 300,000 of the labelled training pixels | `scripts/train/fit_deployed_baselines.py` |
| NDVI threshold | forest where NDVI > 0.43; threshold picked from -0.2 to 1.0 in steps of 0.005 by mean IoU on the training pixels | `scripts/train/fit_deployed_baselines.py`, `model_stats_v2.json` |

The U-Net is the main model. LightGBM and the NDVI threshold are baselines, kept so that every map can be compared
with a simpler method. In the yearly Hasdeo runs from Dec 2026-Jan 2027 on, LightGBM has one more use only: the
shared layer, the pixels where the U-Net and the LightGBM 1 ha change maps both show change
(`scripts/predict/make_shared_change.py`). The LightGBM change map and its scores are not released.

## Training data

- Input: dry-season (1 Dec - 31 Jan) median composites of Sentinel-2 L2A for the 28.16 x 28.16 km Hasdeo Arand
  grid (`hasdeo_large` in `configs/aois.yaml`), seasons Dec 2022-Jan 2023 and Dec 2024-Jan 2025 (`t1` and `t2` in
  the Phase 1 file names); `scripts/data/fetch_composite.py`, `docs/DATASHEET.md`. Both composites are in the release `composites-v1`.
- Labels: automatic, not hand-drawn. Forest = Dynamic World tree probability (dry-season mean) > 0.6 and ESA
  WorldCover 2021 tree cover; non-forest = Dynamic World < 0.2 outside WorldCover tree cover, < 0.1 inside it; all
  other pixels are ignored. `scripts/data/build_labels.py`.
- Windows: every 256 px window at stride 128 with at least 20% labelled pixels, both seasons
  (`src/defmon/metrics.py`, `all_windows`). The released models saw all of Hasdeo; nothing was held out.

## Evaluation

The only accuracy measured for these exact files is on Singrauli, a region they never saw:

| result | number | script | reference file(s) |
|---|---|---|---|
| Singrauli 2024-25 overall accuracy, U-Net ensemble / LightGBM / NDVI threshold | 86.2 / 87.1 / 83.0% (SE 4.1 / 4.0 / 4.7) | `scripts/evaluate/score_forest_points.py` | `singrauli_t2_refpoints_key.csv`, `singrauli_t2_refpoints_strata.json`, `singrauli_t2_refpoints_merged.csv` |

Accuracies are Stehman (2014) estimates on hand-labelled reference points (forest / non-forest answers; unsure
points reported separately), stratified by the U-Net map. As stated before scoring (`docs/PREREGISTRATION.md`),
differences between the three models below about 10 percentage points are unlikely to be detected with this sample.

For context, models trained with the same recipes but without the scored area (out-of-fold, not these files):

| result | number | script | reference file(s) |
|---|---|---|---|
| U-Net mIoU on held-out automatic labels (block CV, out-of-fold) | 0.9989 | `scripts/evaluate/report_strip_cv.py` | none (automatic labels) |
| Hasdeo 2024-25 overall accuracy vs hand check, U-Net / LightGBM / NDVI | 77.0 / 79.7 / 79.7% (SE 4.8 each) | `scripts/evaluate/score_oof_maps.py` | `hasdeo_t2_checkpoints_key.csv`, `hasdeo_t2_checkpoints_labelled.csv` |
| Hasdeo canopy change 2022-23 to 2024-25, U-Net 1 ha change map (rule in `docs/PREREGISTRATION.md`) | forest-loss area 127.3 ha (95% CI 81.1-173.5) vs 236.5 ha mapped; user's accuracy of mapped change 53.8% (14 / 26, 95% CI 34.3-73.4) | `scripts/evaluate/score_change_points.py` | `hasdeo_large_change_refpoints_key.csv`, `hasdeo_large_change_refpoints_strata.json`, `hasdeo_large_change_refpoints_to_label_labelled.csv` |

The gap between the first two U-Net rows is the main caveat: high agreement with the automatic labels does not
carry over to human reference points. The change row is the Phase 1 accuracy of the change rule the yearly layer
uses, measured with out-of-fold models, not these files (one yearly map made with these files has been measured
since, see Limits): only about half of the decided points in mapped change were forest loss, and the mapped area
was larger than the estimated loss area.

**Hasdeo is in-sample.** The released models were trained on automatic labels covering all of Hasdeo, including
the places of every Hasdeo reference point. So no accuracy of these files on the Phase 1 Hasdeo points is
reported: it would be in-sample. Hasdeo maps from new seasons are out-of-sample in time only, and their accuracy
is unknown until new points are labelled (one season pair so far, see Limits).

## Software

- Trained with torch 2.11.0+cu128, segmentation_models_pytorch 0.6.0, timm 1.0.31, LightGBM 4.7.0
  (`phase1-windows-environment.txt`, a release file; Windows; U-Nets on a laptop GPU, LightGBM on the CPU).
- Yearly inference uses torch 2.15.0: the CPU build on Linux (`docker/torch-cpu.txt`, `requirements-linux.lock.txt`)
  and the CUDA 13.2 build on the laptop (`requirements-laptop-phase2.lock.txt`, a release file). torchvision moved with
  torch (0.26.0 to 0.29.2); segmentation_models_pytorch, timm and LightGBM are the same versions as in training.
- GPU (fp16) and CPU (fp32) probabilities can differ slightly. `parity_fixtures_v2.npz` holds both, and the
  tolerances a new machine must meet are in `docs/PREREGISTRATION.md`.

## Intended use

- Forest / non-forest probability for dry-season (Dec - Jan) median composites made with
  `scripts/data/fetch_composite.py` (Earth Search `sentinel-2-c1-l2a`, same band set, cloud mask and scaling) for
  the areas in `configs/aois.yaml`.
- Input to the yearly change layer, reported as "detected canopy change with stated uncertainty".

## Not intended for

- Other seasons: the models only saw Dec - Jan composites, and Feb - Mar is leaf-off (`configs/aois.yaml`).
- Other sensors or other processing of Sentinel-2.
- Other regions without a new accuracy check: one held-out region is not enough to expect the same accuracy
  elsewhere.
- Claims about single pixels, about legality, or about who caused a change.

## Limits

- One person labelled all reference points, using undated Esri World Imagery (viewed only) and the Sentinel-2 chips.
- The automatic labels skip every pixel where the two label sources are not confident, so mixed and edge pixels
  were never seen in training.
- Singrauli accuracy is measured for one season (2024-25) only.
- The accuracy of yearly change maps made with these files is measured for one map only: the Hasdeo U-Net 1 ha change
  map of Dec 2024-Jan 2025 -> Dec 2025-Jan 2026 (the same file as in release `audit-2026-hasdeo`), on stratified
  reference points (`reference/hasdeo_large_dj2025_dj2026_9b_draw1_score.txt`). One labeller, who knew the hypothesis
  being tested; the before season was a training season, so that map is in-sample. Other yearly maps: not measured.
- The shared layer is shown because a pre-registered test on that same map supported it: 19 of 19 decided points
  where both models map change were loss, against 7 of 10 where only the U-Net does (Fisher one-sided p = 0.0328).
  10 of the 20 points where only the U-Net maps change were undecided; counting the undecided points against the
  test, the one-sided p is 0.3025. A re-test on the published Dec 2026-Jan 2027 map is pre-registered
  (`docs/PREREGISTRATION.md`).

## Licence

Code: MIT (`LICENSE`). Model weights and the other release files: CC BY 4.0 with the credit lines in
`DATA_ATTRIBUTION.md` (`LICENSE-outputs.md`).

The U-Net weights were fine-tuned from the ImageNet-pretrained ResNet-34 encoder weights that
segmentation_models_pytorch 0.6.0 downloads from https://huggingface.co/smp-hub/resnet34.imagenet (revision
7a57b34f723329ff020b3f8bc41771163c519d0c; licence given there as "other"; its card names
https://download.pytorch.org/models/resnet34-333f7ec4.pth as the original weights). Those pretrained weights have
their own upstream terms; CC BY 4.0 covers this project's contribution.
