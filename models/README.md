# Which model is this?

Made from [`registry.json`](registry.json) by `scripts/check_registry.py --write`; do not edit by hand.
The registry is the one record of which model made which map and which result. Every hash in it is also in a
committed file or a release file, and `tests/test_registry.py` compares them. The numbers themselves are in
[`docs/RESULTS.md`](../docs/RESULTS.md).

## Models

| model | status | what it is |
|---|---|---|
| [`models-v2`](https://github.com/Alternateacc-1/deforestation-monitor-india/releases/tag/models-v2) | released | U-Net ensemble (3 seeds), LightGBM and an NDVI threshold, all fitted on all labelled pixels of Hasdeo Arand, Dec 2022-Jan 2023 and Dec 2024-Jan 2025. The first and only model release; v2 is the second label rule. |
| `hasdeo-block-cv` | not released | U-Net (seed 0), LightGBM and the NDVI threshold, each fitted 4 times with one quadrant of Hasdeo Arand left out (4-fold spatial block cross-validation); every pixel is predicted by the model that never saw its quadrant (out-of-fold). |
| `hasdeo-strip` | not released | U-Nets of the honest strip test, seeds 0, 1 and 2, trained on one geographic block split of Hasdeo Arand and tested on the other side of a gap. |

Status words: released: published as a GitHub release, files checked by sha256; superseded: released, then replaced by a newer release (named in superseded_by); not released: trained and scored, but its files were never published.

## Lineage

```mermaid
flowchart LR
  nhasdeo_large_t1_composite_tif["hasdeo_large_t1_composite.tif<br>composites-v1"]
  nhasdeo_large_t2_composite_tif["hasdeo_large_t2_composite.tif<br>composites-v1"]
  L["labels (Dynamic World + ESA WorldCover)"]
  nhasdeo_large_t1_composite_tif & nhasdeo_large_t2_composite_tif & L --> nmodels_v2["models-v2 (released)"]
  nhasdeo_large_t1_composite_tif & nhasdeo_large_t2_composite_tif & L --> nhasdeo_block_cv["hasdeo-block-cv (not released)"]
  nhasdeo_large_t1_composite_tif & nhasdeo_large_t2_composite_tif & L --> nhasdeo_strip["hasdeo-strip (not released)"]
  nmodels_v2 --> nhasdeo_yearly_2026["hasdeo-yearly-2026"]
  nmodels_v2 --> nhasdeo_yearly_2026_lgbm["hasdeo-yearly-2026-lgbm"]
  nmodels_v2 --> nsingrauli_2025["singrauli-2025"]
  nhasdeo_block_cv --> nhasdeo_phase1_change_strata["hasdeo-phase1-change-strata"]
  nhasdeo_block_cv --> nhasdeo_oof_2025["hasdeo-oof-2025"]
```

## Which model and map is behind each result

Rows as in `docs/RESULTS.md`, where each row also names its script and reference files.

| table | result | model | map |
|---|---|---|---|
| Key results | U-Net mIoU on held-out automatic labels (block CV, out-of-fold) | `hasdeo-block-cv` | - |
| Key results | Overall accuracy vs hand-labelled points, U-Net / LightGBM / NDVI threshold: Hasdeo 2024-25 (out-of-fold), Singrauli 2024-25 (held out) | `hasdeo-block-cv`, `models-v2` | `hasdeo-oof-2025`, `singrauli-2025` |
| Key results | Phase 1 change map, Hasdeo Dec 2022-Jan 2023 -> Dec 2024-Jan 2025 (2-year interval, out-of-fold models) | `hasdeo-block-cv` | `hasdeo-phase1-change-strata` |
| Key results | First yearly map, Hasdeo Dec 2024-Jan 2025 -> Dec 2025-Jan 2026 (1-year interval, released models) | `models-v2` | `hasdeo-yearly-2026` |
| Key results | Same map: is change that both models show more often loss? | `models-v2` | `hasdeo-yearly-2026`, `hasdeo-yearly-2026-lgbm` |
| All Phase 1 results | U-Net mIoU, honest strip test, labelled pixels (3 seeds) | `hasdeo-strip` | - |
| All Phase 1 results | U-Net mIoU, block-CV out-of-fold, labelled pixels | `hasdeo-block-cv` | - |
| All Phase 1 results | Hasdeo overall accuracy vs hand check, U-Net / LightGBM / NDVI | `hasdeo-block-cv` | `hasdeo-oof-2025` |
| All Phase 1 results | Singrauli overall accuracy, U-Net / LightGBM / NDVI | `models-v2` | `singrauli-2025` |
| All Phase 1 results | Hasdeo forest-loss area, Dec 2022-Jan 2023 to Dec 2024-Jan 2025 | `hasdeo-block-cv` | `hasdeo-phase1-change-strata` |
| All Phase 1 results | User's accuracy of the U-Net change map | `hasdeo-block-cv` | `hasdeo-phase1-change-strata` |
| All Phase 1 results | Decided change points that are loss: shared with LightGBM / U-Net only | `hasdeo-block-cv` | `hasdeo-phase1-change-strata` |
| All Phase 1 results | U-Net change pixels with Hansen loss within 30 m: shared / U-Net only | `hasdeo-block-cv` | - |
| All Phase 1 results | Labeller self-agreement, 30 hand-check points labelled twice | none (no model) | - |

## Maps behind the accuracy numbers

| map | file | sha256 | status | recorded in |
|---|---|---|---|---|
| `hasdeo-yearly-2026`: Hasdeo U-Net 1 ha change map, Dec 2024-Jan 2025 -> Dec 2025-Jan 2026 | `hasdeo_large_dj2025_dj2026_change.tif` | `c56ff429fda487dacdd5acbca359b388d8fe8e63cf1c47baa7bbfa7e4f443a7b` | released | `reference/hasdeo_large_dj2025_dj2026_9b_draw1_strata.json` |
| `hasdeo-yearly-2026-lgbm`: Hasdeo LightGBM 1 ha change map of the same pair, for the sample and the test only | `hasdeo_large_dj2025_dj2026_lgbm_change.tif` | `ee892af78b59fa8dbbbd435f4aebb791d4f7f22c57f47be3f9077cb37fd56d08` | not released | `reference/hasdeo_large_dj2025_dj2026_9b_draw1_strata.json` |
| `singrauli-2025`: Singrauli U-Net ensemble forest map, Dec 2024-Jan 2025 | `singrauli_t2_unet_deployed.tif` | `4ca66574cdde4497412e4752e4c796a386bbc2ff48d52f70b669ae8bb114f0ee` | not released | `reference/singrauli_t2_refpoints_strata.json` |
| `hasdeo-phase1-change-strata`: Hasdeo strata of the Phase 1 change map, Dec 2022-Jan 2023 -> Dec 2024-Jan 2025 (change, stable forest, possible loss, other) | `hasdeo_large_strata.tif` | `2c039716df77a3376704a71467a9c805c661d4afdcb3d83ed5dd9d8ce1ae9865` | not released | `reference/hasdeo_large_change_refpoints_strata.json` |
| `hasdeo-oof-2025`: Hasdeo out-of-fold forest maps, Dec 2024-Jan 2025 (U-Net, LightGBM, NDVI) | `unet_cv_t2_prob.tif, lgbm_cv_t2_prob.tif, ndvi_cv_t2_pred.tif` | not recorded | not released | `scripts/evaluate/score_oof_maps.py` |

- `hasdeo-yearly-2026`: The sample was drawn from the pilot's files; the change map file is the same in both releases, the forest score maps are not.
- `singrauli-2025`: The LightGBM and NDVI maps scored on the same points have no recorded hash.
- `hasdeo-oof-2025`: No hash was recorded for these maps.

## models-v2

Release [`models-v2`](https://github.com/Alternateacc-1/deforestation-monitor-india/releases/tag/models-v2) at commit `89abf134c3bea4ee0c0dc17154b8dc00ae4d819f`; model card [`MODEL_CARD.md`](../MODEL_CARD.md).

| file | role | sha256 | md5 on the training machine |
|---|---|---|---|
| `unet_all_seed0_v2.pt` | U-Net weights, seed 0 | `805042153ff7c210037fb680d30dea451622d6b42af6dc94dc745f197db01cde` | `25687a2ff1c41aef37e390e5998f574e` |
| `unet_all_seed1_v2.pt` | U-Net weights, seed 1 | `2990d130f90e17a151ab74461d14b1913825f25225d5ef4698e9c8b4e91f16c9` | `b1172cc98aeb111cb74b76e39e1e05c6` |
| `unet_all_seed2_v2.pt` | U-Net weights, seed 2 | `0e638660c60a0f5da6499edf10e91343c1fb87ed4f92c96578063b75121bff79` | `3484875916a75c669716c9a2113fc300` |
| `lgbm_all_v2.txt` | LightGBM model | `59ffde3133e7d040da91488c9be189da0c36b5f72df4bfbcdd1cc94e4b00fb9f` | `8f76c0cbba94323a162e7e0f9ef44c82` |
| `model_stats_v2.json` | band order, normalisation, NDVI threshold, ensemble rule | `846b03cabadcd313678b7d638b45173a8f81d74df0d0a7634400a757b82616d0` | - |
| `train_stats_v2.json` | training distribution, the baseline of the drift report | `87b8e6b7c4a9bb8da98223305e5c6922cd3aff642a13cd6cd3f9c8e7153f7dc2` | - |
| `parity_fixtures_v2.npz` | fixed inputs and outputs, to check another machine | `66e064494fe859f7962d86189f39c0aa148e9d8c22c6b9ab616c0098fbebd218` | - |
| `phase1-windows-environment.txt` | package versions of the training environment | `aa0de96f10b339c26dacbf428c10d9ae3b42f1604644fd85ae0758826308040a` | - |
| `requirements-laptop-phase2.lock.txt` | package versions of the environment that made the fixtures | `cdbde9143235deabf60089c9e7d723c1a5217b427c25e6a162004741b35c6ed6` | - |

Parts:

- `unet_deployed`: mean of the forest probabilities of the 3 U-Net seeds; the main model (`unet_all_seed0_v2.pt`, `unet_all_seed1_v2.pt`, `unet_all_seed2_v2.pt`, `model_stats_v2.json`)
- `lgbm_all_v2`: LightGBM baseline; in yearly Hasdeo runs from Dec 2026-Jan 2027 also the second model of the shared layer (`lgbm_all_v2.txt`, `model_stats_v2.json`)
- `ndvi_all_v2`: NDVI threshold baseline, no weights file (`model_stats_v2.json`)

Training data:

- `hasdeo_large_t1_composite.tif` (Dec 2022-Jan 2023, release `composites-v1`): sha256 `6449de4846f9dab045a84f845172c23c8bc94e7f2ff07d7b4dce82234f28c355`, md5 `bf9116fba2b09a9db33c0597bb5bdd69`
- `hasdeo_large_t2_composite.tif` (Dec 2024-Jan 2025, release `composites-v1`): sha256 `0538d8a30a07c8d5fd46b69ee8d720c573f9cfeb84cb1778505975015d0d4a50`, md5 `70ae7314be2c3b7f7093ed441f88cbd8`
- `hasdeo_large_t1_labels.tif` (Dec 2022-Jan 2023): md5 `4185daf09638015acf3ca598e2e8afc2`
- `hasdeo_large_t2_labels.tif` (Dec 2024-Jan 2025): md5 `07bf6b05a5d6933d68f122c2fb280e59`
- Labels: Not released: they are made from Dynamic World and ESA WorldCover with an Earth Engine account. The md5 in the manifest is the only hash recorded when they were made. Rule: labels.current in docs/manifest_hasdeo_large.json; script `scripts/data/build_labels.py`.

Code:

- Public: commit `89abf134c3bea4ee0c0dc17154b8dc00ae4d819f`, `scripts/train/train_unet.py`, `scripts/train/fit_deployed_baselines.py`, `scripts/train/make_model_stats.py`.
- As run, the 3 U-Nets: commit `8a87183c92c9ab97e95965d696da30375a891c85` (private history, cannot be checked from outside; named by the private run log).
- As run, LightGBM and the NDVI threshold: commit `ced92b6ca7e3db7f105e9f22d2d246a21af39ac0` (private history, cannot be checked from outside; by file times its script was committed unchanged after the run, and no record says the working tree was clean).
- The public scripts differ from the private ones in layout, imports and file paths only, and load weights with weights_only=True; no training setting differs.

Environment: `phase1-windows-environment.txt` (release `models-v2`).

Encoder: ImageNet-pretrained ResNet-34 encoder, https://huggingface.co/smp-hub/resnet34.imagenet, revision `7a57b34f723329ff020b3f8bc41771163c519d0c`; licence: the upstream terms of those weights; CC BY 4.0 covers this project's contribution (LICENSE-outputs.md).

Yearly runs: Every yearly release names the models it used in its run_manifest.json (models.release and the sha256 of each file), with the code commit and the Docker image digest of that run.

## Check a download

```bash
t=models-v2   # or composites-v1
u=https://github.com/Alternateacc-1/deforestation-monitor-india/releases/download/$t
mkdir $t && cd $t && curl -fsSLO $u/SHA256SUMS
awk '{print $2}' SHA256SUMS | xargs -I{} curl -fsSLO $u/{}
sha256sum --check --strict SHA256SUMS
```

`release-check.yml` does the same on GitHub, compares the md5 with the training machine's manifest, and runs
`scripts/check_registry.py` against the releases.
