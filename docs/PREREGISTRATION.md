# Pre-registration: rules fixed before the results

This is a curated extract of the project's dated decision log. Each rule below was written down (with its date)
before the result it governs was computed or looked at. The full log, with every decision and its reason, is kept in
the private development repository and can be shown to reviewers on request. Where a rule was changed, the change
and its date are listed too; no rule was changed after its result was seen unless that is stated.

## Phase 1

**2026-12-07 - Labels and label checks**
- Label rule: forest = Dynamic World tree probability (dry-season mean) > 0.6 and ESA WorldCover 2021 tree cover;
  non-forest = Dynamic World < 0.2 and not WorldCover tree; everything else "ignore". Hansen and NDVI are never
  used in labels.
- Blind hand check: the labelling sheet holds only point id and coordinates; the key stays separate until scoring.
  Points >= 100 m apart.
- Decision rule for a stricter non-forest rule, written before the rule-check points were labelled: if >= 70% of the
  decided "added" points are non-forest, the new rule is accepted as is; otherwise WorldCover-tree pixels stay ignore
  unless Dynamic World < 0.1. Unsure clause (added before any answer was looked at): if fewer than 10 of the 20 added
  points are decided, the check fails and the stricter rule applies. Outcome: the unsure clause fired (8 of 20
  decided), so the stricter rule applies (no choice made).

**2026-12-07 - Splits and training**
- Honest split = geographic blocks with a 2-tile (5.12 km) gap (from the semivariogram range); val / test side picked
  by a pre-set rule on label statistics only, before any training. Two leaky comparison splits with the same shares.
- Pre-set rule A: if the honest model's val mIoU at step 4000 is > 0.005 below its best, stop before the CV runs.
  Pre-set rule B: if |honest - leaky| test mIoU < 0.01, run seeds 1 and 2 before interpreting the gap.
- Headline metrics fixed in advance: per-class F1 and IoU, mean IoU, balanced accuracy.

**2026-12-08 - Step 4: out-of-fold maps vs the hand-check points**
- Fold rule (replaced before any scoring because one fold had only 15 decided points): re-run fold 3 with seeds 1
  and 2; if both reach OOF mIoU >= 0.998 on its labelled pixels, average the last 5 checkpoints for all folds,
  otherwise keep seed 0 and report fold 3 as a region effect.
- Primary result: Stehman (2014) overall accuracy over all strata of the 10 km box for the U-Net, LightGBM and NDVI
  maps, with SEs, plus exact McNemar tests between the three maps. Everything else is secondary. Reported as it comes:
  no reruns, no code or rule changes after seeing it.

**2026-12-08 - Step 5: Singrauli (held-out region)**
- Deployed U-Net (3 seeds, trained on all Hasdeo labels) fixed before the Singrauli reference sample; nothing in it
  depends on Singrauli. Normalisation from Hasdeo pixels only.
- Blindness: no Singrauli model map, label or layer statistic seen before the reference points were labelled.
- Primary result: Stehman (2014) overall accuracy on the Singrauli reference points (t2, decided points; strata =
  forest / non-forest of the deployed U-Net map) for the U-Net, LightGBM and NDVI, with SEs; the test for a difference
  between two maps is the Stehman paired difference D / SE(D), two-sided, with Holm correction over the 3 pairs
  (family-wise alpha 0.05). Stated in advance: differences below ~10 pp are unlikely to be detected and are reported
  as "no detectable difference", not as "equal".
- Deviation, recorded after labelling and before scoring: the planned check of dated Google Earth Pro imagery for
  doubtful points was not done for any point. The reference is the labeller's reading of the undated Esri World
  Imagery view together with the Sentinel-2 chips of both seasons, not an independent dated reference. The page's
  date box (`ge_image_date`) holds the date of the Sentinel-2 chip the labeller relied on.
- The 5 points whose date box held a first-season chip date got a blind re-check; the merge rule (re-check answer
  and date replace the first ones) was fixed before scoring. The first-pass result is reported as a sensitivity check.

**2026-12-08 - Step 6: canopy change, Hasdeo (written before any change map existed)**
- Change rule: candidate loss = P(t1) >= 0.75 and P(t2) <= 0.25 (U-Net out-of-fold forest probability); 3 x 3
  morphological opening; 8-connected patches; patches < 1 ha removed. A 0.5 ha map is a sensitivity map only.
- Strata: 1 change, 2 stable forest (P > 0.5 at both dates), 3 possible loss (P(t1) > 0.5, P(t2) <= 0.5, outside
  change), 4 other. 80 points: 32 / 16 / 16 / 16; stratified random, seed 42, >= 100 m apart, change stratum first,
  ids shuffled. Pre-set fallbacks for too little change (50 m spacing, merging the possible-loss stratum, "no change
  mapped").
- Reference loss: forest at t1 and non-forest at t2 inside a cleared patch of about >= 1 ha; undecided combinations
  fixed in advance; unsure bounds reported.
- Empty-stratum rule: every stratum needs >= 2 decided points, otherwise the area and producer's accuracy are "not
  estimable", with bounds.
- Hansen Global Forest Change comparison: descriptive only, no pass / fail, nothing tuned after it; main = U-Net 1 ha
  map vs Hansen 2023-24 loss with tree cover 2000 >= 10%. Prediction written before the run: Hansen agreement is
  lower for change mapped by the U-Net only than for change mapped by both the U-Net and LightGBM.

**2026-12-09 - Singrauli self-consistency re-check (prepared, postponed, not labelled)**
- 20 of the 95 first-pass reference points not re-checked before, seed 2026, simple random sample; compared with the
  first-pass answers; agreement with unsure as a class and on points decided both times, each with a Wilson interval.
  Fixed before the draw.

## Phase 2 (annual Dec-Jan audit; fixed 2026-12-09, before any Phase 2 code or yearly map exists)
- Hasdeo first; Singrauli is added after the Hasdeo pilot works, with its change layer labelled "not validated". A
  Singrauli change layer needs its change rule, wording and a little-change fallback written down first.
- Main change layer: U-Net only, with the Phase-1 change rule; 1-year interval, labelled "accuracy not measured".
- Data-quality gate thresholds: >= 5 full-cover Sentinel-2 items with cloud < 40% per season; >= 99.0% of grid pixels
  with all 6 bands valid; >= 95% of grid pixels with >= 3 valid observations (new season); grid equal to the
  configuration. Otherwise the year is published as "insufficient data" (or the run stops on an error).
- CPU parity tolerances (fixed before the test fixtures exist, never changed after a failure): runner CPU vs laptop
  CPU max |difference| <= 1e-4 in the 3-seed mean probability; runner CPU vs laptop GPU (fp16) mean |difference| <=
  0.001 and <= 0.1% of pixels changing side of 0.25 / 0.5 / 0.75; LightGBM equal to 1e-6.
- Published releases are immutable; a re-run of a published year becomes a new release (`audit-YYYY-r2`); tags are
  never reused. (Tag names per region from 2026-12-10, see below.)
- A Hasdeo validation of the first yearly map (Dec 2024 - Jan 2025 -> Dec 2025 - Jan 2026) will be done; its sample
  design, strata, allocation and a pre-registered test of the "both models agree" observation (statistic, direction,
  alpha, outcome wording, little-change fallback) are added here before the pilot download.

**2026-12-09 - Phase 2 pipeline rules (fixed before any yearly map; review changes 2026-12-10, also before)**
- Seasons: key `djYYYY` = 1 Dec of YYYY-1 to 31 Jan of YYYY (dates only, whole days in UTC); the Phase 1 names are
  aliases: t1 = dj2023, t2 = dj2025, t3 = dj2026. A yearly run compares dj(Y-1) with djY and starts from 1 Feb of Y.
- Valid pixel: all 6 bands present (not NaN) in a composite. A pixel not valid in either composite is never change;
  it is masked before the 3x3 opening and is 255 in the change maps. Each forest score map is NaN where its own
  composite is not valid. The Phase 1 maps are unchanged (no mask there; checked pixel-identical).
- Change rule: shared with Phase 1 (score before >= 0.75 and after <= 0.25, 3x3 opening, 8-connected patches >= 1 ha
  = 100 px); a 0.5 ha map (>= 50 px) is published as a sensitivity layer only, without polygons or chips.
- Model: the released 3-seed U-Net ensemble (models-v2, checked by sha256) only, both seasons predicted again in every
  run, on the CPU with 4 threads (fp32). Only maps made this way are released; a GPU run is for comparison only.
- Download: an estimate from metadata (scl + 6 bands) is required first, with a cap of 1300 MB per region and season;
  the download uses exactly the estimated items and stops when it reads more than 1.25 x the estimate + 20 MB.
- Valid-observation count: scenes per pixel with SCL class 4, 5 or 6 and all 6 bands non-zero; published as its own
  layer.
- Before composite: the published composite of the earlier season, checked against composites-v1 or against the
  run_manifest.json of that season's yearly release (`audit-YYYY` or `audit-YYYY-rN`, never a pilot or dry run).
  (Replaced on 2026-12-10 by the before-composite rule below.)
- Patches: numbered in raster-scan order of their first pixel; area = pixel count x 0.01 ha; polygons in EPSG:4326,
  7 decimals. Chips: square, longer box side + 10 px per side, at least 64 px, reflectance 0-0.3 shown as 0-255.
- Files: every raster is a Cloud-Optimized GeoTIFF (overviews NEAREST for change and count layers, AVERAGE for scores);
  the STAC catalog is validated offline; SHA256SUMS lists every file.
- Logs and printed output carry no mapped areas or patch counts; those are only in the released files.

**2026-12-10 - Data-quality gate, drift report, before composite (fixed before any gate or drift result)**
- Gate thresholds (unchanged): >= 5 Sentinel-2 items with cloud < 40% whose footprint holds the whole grid, counted as
  distinct acquisition dates (items of the same day make one scene); >= 99.0% of grid pixels with all 6 bands valid;
  >= 95% of grid pixels with >= 3 valid observations; grid (CRS, size, transform) equal to the configuration. Values in
  configs/quality.yaml; exactly 99.0% / 95% passes.
- The item check uses the metadata of the download estimate and runs before any download; a year with too few items
  downloads nothing. The pixel checks run on the new season; the before composite (a published composite that passed
  the gate, or a Phase 1 composite) gets the grid and valid-pixel checks again.
- Outcomes: PASS (maps published); INSUFFICIENT_DATA (too few items, too few valid pixels or observations in the new
  season: a release with the gate report and the drift report only, no maps and no composite); ERROR (a broken or
  missing input, a wrong grid, a before composite that fails, a model hash mismatch, any crash: the run fails and
  nothing is published).
- Before composite: the latest earlier season with a published composite. Going back one year at a time: a Phase 1
  composite (composites-v1) is used; otherwise the latest release of that year (`audit-YYYY-<region>`, then `-r2`,
  `-r3`, ...): PASS -> its composite (sha256 from its run manifest); INSUFFICIENT_DATA -> one more year back; a missing
  year or any other state stops the run. So after an insufficient year the interval is 2 years (or more), and the
  summary says so.
- Release tags per region: `audit-YYYY-<region>`, re-runs `audit-YYYY-<region>-rN`; yearly releases are never deleted.
  (Region = its short name, from 2026-12-10: see below.)
- Drift report (descriptive only: no cut-off labels, no number changes the run), against the training statistics of
  models-v2: for the new season's composite (pixels valid in all 6 bands), per band the mean shift in training standard
  deviations, the share outside the training 1-99% range, and a population stability index over the 10 training decile
  bins (10% expected per bin; an empty bin counted as 0.01%). For published maps also the forest share (score > 0.5)
  and the share of scores between 0.25 and 0.75, per season. Stated with it: about 2% of pixels fall outside a 1-99%
  range without any drift, and a change in forest share can be real change.
- Logs and printed output carry the gate status, item counts and the names of failed checks only; shares and drift
  numbers are only in the released files.

**2026-12-10 - Release tag names (before any yearly or pilot release)**
- Each region has a short name in configs/aois.yaml: hasdeo_large -> `hasdeo`, singrauli -> `singrauli`. Yearly
  releases are `audit-YYYY-<short name>` (e.g. `audit-2026-hasdeo`), re-runs `audit-YYYY-<short name>-r2`, `-r3`, ...;
  the pilot is `pilot-YYYY-<short name>-<run id>`. "audit-YYYY" above means the yearly release of each region.
