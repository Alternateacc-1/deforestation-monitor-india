# Results

Every number below is copied from a committed file named in its row; nothing here is new. Rules fixed before each
result: `docs/PREREGISTRATION.md`. Change is reported as "detected canopy change with stated uncertainty".

## Key results

| what was measured | result | source |
|---|---|---|
| U-Net mIoU on held-out automatic labels (block CV, out-of-fold) | 0.9989 | `scripts/evaluate/report_strip_cv.py`; its output [`metrics_strip_cv_v2.csv`](metrics_strip_cv_v2.csv), row unet / cv_all / pooled / all, column `miou` |
| Overall accuracy vs hand-labelled points, U-Net / LightGBM / NDVI threshold: Hasdeo 2024-25 (out-of-fold), Singrauli 2024-25 (held out) | Hasdeo 77.0 / 79.7 / 79.7% (SE 4.8 each); Singrauli 86.2 / 87.1 / 83.0% (SE 4.1 / 4.0 / 4.7) | `MODEL_CARD.md` |
| Phase 1 change map, Hasdeo Dec 2022-Jan 2023 -> Dec 2024-Jan 2025 (2-year interval, out-of-fold models) | user's accuracy 53.8% (14 / 26, 95% CI 34.3-73.4); forest-loss area 127.3 ha (95% CI 81.1-173.5) vs 236.5 ha mapped | `MODEL_CARD.md` |
| First yearly map, Hasdeo Dec 2024-Jan 2025 -> Dec 2025-Jan 2026 (1-year interval, released models) | user's accuracy 93.5% (95% CI 87.1-100.0; undecided = loss 96.8%, = not loss 82.1%); estimated loss 180.1 ha (95% CI 167.7-192.5) against 192.6 ha mapped | [score file](../reference/hasdeo_large_dj2025_dj2026_9b_draw1_score.txt) |
| Same map: is change that both models show more often loss? | 19 of 19 decided points loss where both models map change (95% Wilson 83.2-100.0), against 7 of 10 where only the U-Net does (95% Wilson 39.7-89.2; 10 of its 20 points undecided); Fisher one-sided p = 0.0328; counting the undecided points against the test, p = 0.3025 | [score file](../reference/hasdeo_large_dj2025_dj2026_9b_draw1_score.txt) |

Terms: user's accuracy = the share of mapped change that the hand-labelled points show as forest loss; out-of-fold =
made by a model that never saw that area; undecided = a point where an "unsure" answer leaves loss open.

![Overall accuracy against hand-labelled points, U-Net, LightGBM and NDVI threshold, Hasdeo and Singrauli](img/evaluation_gap.png)

The chart shows the second row (numbers from `MODEL_CARD.md`, drawn by `scripts/site/make_figures.py`).

## How to read these rows

- The first two rows are the Phase 1 finding: near-perfect agreement with automatic labels does not carry over to
  human reference points, where the U-Net shows no detectable difference from a single NDVI threshold (differences
  below about 10 points are unlikely to be detected with these samples).
- Why 53.8% and 93.5% differ: they are user's accuracies of two different maps, not a before and after. The
  53.8% (likely optimistic) is a 2-year map of out-of-fold models; the 93.5% is one 1-year map of the released
  models. For that map "the before season was a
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

## All Phase 1 results

Accuracies are Stehman (2014) estimates on decided reference points (forest / non-forest answers; "unsure" points are
reported separately), with standard errors.

| result | number | script | reference file(s) |
|---|---|---|---|
| U-Net mIoU, honest strip test, labelled pixels (3 seeds) | 0.9992 +- 0.0002 | `scripts/evaluate/report_strip_cv.py` (printed; mean of 3 seeds, not in the CSV) | none (automatic labels) |
| U-Net mIoU, block-CV out-of-fold, labelled pixels | 0.9989 | `scripts/evaluate/report_strip_cv.py`; output [`metrics_strip_cv_v2.csv`](metrics_strip_cv_v2.csv), row unet / cv_all / pooled / all, column `miou` (made 8 Dec 2026 by an earlier version of the script under an earlier file name; bytes unchanged) | none (automatic labels) |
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
