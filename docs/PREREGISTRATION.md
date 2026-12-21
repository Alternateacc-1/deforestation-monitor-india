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
  (Added on 2026-12-10, see the last section.)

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

**2026-12-10 - Statements, re-runs, interval study, Hasdeo validation (before the pilot download)**

Layers, interval, gate
- Published per region and year: the forest score map of each season (U-Net 3-seed ensemble, CPU), the 1 ha change
  map (main layer), the 0.5 ha change map (sensitivity only, no polygons or chips), the patches file with chips, the
  new season's valid-observation count and composite, the gate and drift reports. No LightGBM or NDVI layer, except
  the shared layer below, and only after a "supported" test result.
- Interval: the season before; after an insufficient-data year the latest earlier published season, so N years (2 or
  more). A missing season is never downloaded again or waited for.
- Data-quality gate frozen as built (configs/quality.yaml sha256
  d4b1c3ff0b47de0cbe443ec6bd4c2572b78afc8664c016cdca621a492d9c5f3e): the item check on the download estimate before
  any download; grids equal to the configuration (transform within 1e-6 m); a broken input, a wrong grid, a before
  composite below 99.0% valid, or an item check that no longer passes after the downloads is an error, checked before
  any "insufficient data" check. A threshold change needs a new dated rule here before the run it applies to, never
  after seeing a map.

Statements (fields in {braces} are filled from the run's manifest; subtitle everywhere: "Detected canopy change with
stated uncertainty.")
- Hasdeo change layer: "Phase-1 check (Hasdeo, Dec 2022-Jan 2023 to Dec 2024-Jan 2025, 2-year interval, U-Net
  out-of-fold 1 ha change map, 80 stratified points, one labeller): 14 of 26 decided mapped-change points were loss
  (user's accuracy 53.8%, 95% CI 34.3-73.4; likely optimistic). Estimated loss 127.3 ha (95% CI 81.1-173.5) against
  236.5 ha mapped. Omission was not measurable. The maps shown use models trained on all Hasdeo labels of Dec
  2022-Jan 2023 and Dec 2024-Jan 2025, and a {N}-year interval. Their accuracy has not been measured. Mapped areas
  are not loss estimates."
- Training-season line: Hasdeo: "Training seasons: before ({season}) {was / was not} a training season; after
  ({season}) {was / was not}." (models-v2 training seasons: Dec 2022-Jan 2023 and Dec 2024-Jan 2025; a new model
  version brings its own list.) Singrauli: "The models were trained on Hasdeo labels only; no Singrauli imagery was in
  the training data."
- Interval longer than 1 year: "{seasons} had insufficient data ({release tags}), so this map compares {before} with
  {after}, a {N}-year interval. The Phase-1 2-year result was for out-of-fold maps of another pair; it does not
  describe this map."
- Hasdeo forest layer: "The models were trained on Hasdeo labels of Dec 2022-Jan 2023 and Dec 2024-Jan 2025. No
  accuracy has been measured for these season maps; a season that was a training season is in-sample."
- Singrauli forest layer: "Forest = model score above 0.5. Deployed U-Net overall accuracy 86.2% (SE 4.1) on 100
  reference points (74 decided), measured on the Phase-1 map of Dec 2024-Jan 2025 only (one labeller, Esri view +
  Sentinel-2 chips). Other seasons: not measured." Singrauli change layer: "Not validated: no accuracy has been
  measured for any Singrauli change map. Mapped areas are not loss estimates."
- After the Hasdeo validation below, from the first February run after its result is committed, one more Hasdeo
  change-layer line: "Hasdeo validation of the Dec 2024-Jan 2025 -> Dec 2025-Jan 2026 map (models-v2, 1-year interval,
  80 stratified points, one labeller, blind to the map): user's accuracy {x}% (95% CI {a}-{b}); estimated loss {y} ha
  (95% CI {c}-{d}) against {z} ha mapped. Measured for that map only." If it was not done: "A planned validation of
  the Dec 2025-Jan 2026 map was not done: {reason}."
- Shared layer, only if shown: "Shown because a test pre-registered on 2026-12-10 supported it: on the Hasdeo Dec
  2024-Jan 2025 -> Dec 2025-Jan 2026 map of models-v2 (one labeller), {k} of {n} decided points where both models map
  change were loss ({x}%, 95% Wilson {a}-{b}), against {k'} of {n'} where only the U-Net does (Fisher one-sided p =
  {p}). Measured for that map only. The 53.8% above does not describe this layer."
- Insufficient data: "No maps are published for this season: the data-quality gate found too little usable
  Sentinel-2 data (gate.json lists the checks). The next yearly run uses the last published composite as its before
  composite, so its interval is longer than one year." No patches: "No change patch of at least 1 ha was mapped for
  this pair." "Accuracy not measured" = a Hasdeo yearly map; "not validated" = Singrauli change.
- These texts go into the release summary, release notes and issue before the pilot runs, so the pilot already uses
  them.

Failure and re-run
- A run publishes a complete release or nothing (draft, then every asset including the run log, then publish); a
  failed run deletes its own draft. Error: fix the cause in a commit, run the same year again (items searched again).
  Insufficient data: a release `audit-YYYY-<short name>` with the gate and drift reports only, final for that year
  unless a dated rule here gives an outside reason (such as reprocessed scenes); a drift number is never a reason.
- A published year is never overwritten: a re-run needs a dated reason here, becomes `-r2`, `-r3`, ..., uses the
  models of the first release and says what changed; no re-run to change a result. Tags are never reused.
- A region joins the scheduled run once its first yearly release exists. A new model version inherits none of these
  statements or the validation result.

Interval study (1-year vs 2-year, fixed before the Dec 2023 - Jan 2024 composite is downloaded)
- That composite passes the same gate (otherwise the study is not done). Out-of-fold U-Net maps for it with the
  Phase-1 cross-validation procedure, checked first by re-making the Dec 2022 - Jan 2023 out-of-fold map pixel for
  pixel. The yearly change rule with its valid mask on both 1-year pairs; their union is the "chained 1-year" map; the
  masked area is reported.
- Scored on the same 80 Phase-1 change points and answers, with their strata. Reported first: the chained map's
  change area and its decided points per stratum. Primary, inside the Phase-1 change stratum (decided points, y = 1
  if loss, x = 1 if inside the chained map): p2 = mean(y), pc = sum(x y) / sum(x), d = pc - p2, SE(d) = sd(z) /
  sqrt(n) with z = x (y - pc) / mean(x) - (y - p2), 95% CI d +- 1.96 SE; "not estimable" if sum(x) < 2. Secondary:
  the same inside the possible-loss stratum and inside stable forest + other together; whole-map user's accuracy only
  if every stratum the chained map touches has >= 2 decided points inside it.
- Prediction (direction only): more mapped change and a lower user's accuracy than the 2-year map. CI excludes 0 in
  that direction -> "supported"; that direction with 0 inside the CI -> "consistent, not detected with this sample";
  otherwise "does not support". Exploratory: the answers are known.

Hasdeo validation of the first yearly map (Dec 2024 - Jan 2025 -> Dec 2025 - Jan 2026, models-v2)
- Maps: the U-Net 1 ha change map and forest score maps of the runner pilot (tag `pilot-2026-hasdeo-<run id>`), and
  the released LightGBM model's change map on the same two composites with the same rule and valid mask (for the
  sample and the test only, never published). The sample key records the tag, the run id and the sha256 of both
  composites, both score maps and both change maps. The Dec 2024 - Jan 2025 season was a training season, so that
  map is in-sample.
- Strata (pixels valid in both seasons only; the rest is reported as "not covered"): 1a both models map change, 1b
  only the U-Net maps change, 2 stable forest (score > 0.5 in both seasons), 3 possible loss (> 0.5 before, <= 0.5
  after, outside 1a / 1b), 4 everything else.
- Sample: 80 points, stratified random, seed 20261210; 1a 20 / 1b 20 / 2 15 / 3 15 / 4 10, drawn in that order.
  Points >= 100 m apart, except a 1a and a 1b point, which need >= 30 m (so the edge of a clearing both models map
  stays in 1b). 50 m fallback only inside 1a or 1b. The number of 1a-1b pairs closer than 100 m is recorded; each
  point is judged on its own.
- Little change: possible loss with < 2,000 pixels is merged into "other" before drawing. A short change stratum
  passes its shortfall to the other change stratum (1a is topped up after 1b); what still does not fit goes equally
  to strata 2, 3, 4 (remainder in that order). No change mapped: the 40 points go +14 / +13 / +13 to strata 2 / 3 /
  4, result "no change mapped", no test.
- Blindness: the pilot stays a draft release (not public) until the labels are committed, then it is published as a
  pre-release. Until then the labeller opens no pilot output (maps, polygons, chips, release, logs, drift reports)
  and no Phase-1 change map, Hansen layer or Phase-1 answer; the pilot is checked by hashes, pass / fail parity and
  the gate status only. If a bug fix changes a change map after the draw, the draw is redone before labelling. The
  first yearly Hasdeo release is made only after the labels are committed; until then the next year's run waits.
- Answers: the Phase-1 change protocol (forest / non-forest / unsure per season, small-clearing tick, loss = forest
  -> non-forest inside a cleared patch of about >= 1 ha). For Dec 2025 - Jan 2026 the Sentinel-2 chips decide; the
  Esri view is undated, context only.
- Estimates (Stehman 2014): user's accuracy of the U-Net change map (1a + 1b) and loss area with 95% CI, unsure
  bounds, the empty-stratum rule; if 1a or 1b has < 2 decided points the combined user's accuracy is "not estimable"
  and each is reported as k / n with a Wilson interval.
- "Both models agree" test, decided before any 2 x 2 table is built: "not testable this year" if 1a or 1b has < 2
  decided points or the smallest reachable one-sided p is >= 0.05. Otherwise one-sided Fisher exact test on the
  decided counts (1a loss share > 1b loss share), alpha 0.05: p < 0.05 -> "supported"; 1a share higher with p >= 0.05
  -> "consistent, not detected with this sample"; otherwise "does not support". Undecided counts and the
  least-favourable result (1a undecided = not loss, 1b undecided = loss) are reported and never change the label.
  Scope: "for the Hasdeo Dec 2024-Jan 2025 -> Dec 2025-Jan 2026 map of models-v2, one labeller".
- Only "supported" changes anything: then a shared layer (pixels where both models' 1 ha change maps agree, valid
  pixels only, Hasdeo only, raster only) is shown from the next February run, with the statement above. Any other
  result is reported in the issue only. If the pilot season has insufficient data, the validation is not done this
  year.

**2026-12-10 - How the parity tolerances are read (before any parity difference was computed)**
- Fixtures: all 4 x 256 x 256 pixels of `parity_fixtures_v2.npz`, differences in float64; a missing value in any
  compared array fails. The U-Net value compared is the 3-seed ensemble mean, the layer that is published.
- Runner CPU vs laptop CPU: max |difference| <= 1e-4. Runner CPU vs laptop GPU: mean |difference| <= 0.001, and at
  most 0.1% of the pixels change side of at least one of: score <= 0.25, score > 0.5, score >= 0.75 (the change rule
  and forest thresholds as used). LightGBM: max |difference| <= 1e-6.
- The runner side is predicted on the CPU with 4 threads, by the same function the yearly run uses. GPU and CPU
  results of the laptop are not compared on the laptop; that comparison runs on the runner only.
- Drift report on the runner vs the laptop, on the fixture input windows: pixel counts, bin counts and the share
  outside the 1-99% range equal; mean, mean shift and PSI within a relative 1e-9.
- Comparing whole yearly maps (missing values, the change-map rule) is written down before the first pilot run.
- Added the same day, before any runner result: "relative 1e-9" for the drift numbers means
  |runner - laptop| <= 1e-9 x max(|laptop value|, 0.001).

**2026-12-10 - Release workflow, dry runs, statement format (before any workflow publishes a release)**
- Statement format: seasons are written by their dates, e.g. "Dec 2024-Jan 2025". The Hasdeo forest-layer sentence
  ends "a season that was a training season (see above) is in-sample." "{season}" / "{seasons}" above are the same
  fields as the before / after season and the seasons stepped over. The training-season line comes from the models
  release (models-v2: Dec 2022-Jan 2023 and Dec 2024-Jan 2025); any other models release stops the run until its own
  statements are written down. The validation line and the shared-layer statement are fixed above; they are filled
  only by the code that comes with their inputs, and a Hasdeo run for 2027 or later stops until then.
- A run publishes nothing else as text: release notes = the subtitle and the statements (no numbers); the audit issue
  = the release summary and a link. The run log is an extra release file, outside SHA256SUMS.
- Dry runs (`dryrun-<run id>`): synthetic inputs made by a script on the region's grid, no Sentinel-2 data; the real
  quality gate, prediction with the released models and release steps; the release is published as a pre-release and
  then deleted with its tag. A dry run uses its own work folder; a real run stops if its folder holds dry-run files.
- Pilot (`pilot-YYYY-<short name>-<run id>`): the workflow stops at the draft and never publishes or deletes it; a
  failed pilot draft is renamed "incomplete run, do not publish". No file size is printed by the workflow; report
  files are not kept as run artifacts for a pilot. Until the validation labels are committed, the labeller checks the
  pilot only through the run's job summary (status, tag, gate status, checksum, file names, pass / fail).
- The workflow refuses to make audit-2026-hasdeo until the validation labels are committed (one commit then lifts the
  refusal; it changes no map). A tag that exists in any form, including a draft, stops a run; re-running a job
  attempt is refused (start a new run).
- The site is built only from published, non-pre-release `audit-YYYY-<short name>` releases (latest re-run per year)
  whose run manifest says not dry run: PASS gives maps, INSUFFICIENT_DATA is listed with no maps, any other status is
  left out; never from drafts, pre-releases, `dryrun-*` or `pilot-*`; no raster on the site.

**2026-12-10 - How the pilot maps of the laptop and the runner are compared (before any pilot map exists)**
- The pilot pair is Dec 2024-Jan 2025 -> Dec 2025-Jan 2026, Hasdeo. The runner runs first; the laptop runs the same
  code commit, with no uncommitted change on either side.
- Same Sentinel-2 items: the laptop's search, before its download, must give the runner's item list with every
  recorded field equal (id, date, cloud cover, processing baseline, update time); otherwise the laptop stops before
  downloading. After the run the downloaded item lists are compared the same way.
- Inputs: the models and the older composite (the same released file on both sides) by sha256. The new composite and
  its valid-count layer: the decoded pixels equal (missing equal to missing) and the same grid, band count and data
  type; their sha256 is recorded but not compared, since two platforms may compress equal pixels differently.
- The data-quality gate status is the same on both sides, and it is PASS. If it is not PASS, no maps exist, none are
  compared and the comparison fails.
- Forest scores, laptop CPU vs runner CPU, each season on its own: the same missing-value pixels; over the other
  pixels, max |difference| <= 1e-4.
- Forest scores, laptop GPU vs runner CPU, each season on its own (this comparison runs on the laptop, where both
  maps exist; for these maps only it replaces the sentence "GPU and CPU results of the laptop are not compared on the
  laptop" in the entry on how the parity tolerances are read): the same missing-value pixels; over the other pixels,
  mean |difference| <= 0.001, and at most 0.1% of them change side of at least one of: score <= 0.25, score > 0.5,
  score >= 0.75. The GPU result is not used for a change map.
- Change maps, 1 ha and 0.5 ha, laptop CPU vs runner CPU, each on its own: the same no-data pixels; the number of
  other pixels that differ, times 1000, is at most the runner's number of change pixels; if the runner map has no
  change pixel, the maps must be equal.
- What a failure means: if an input, item, code or gate check fails, the map comparison is not used and the cause is
  reported. If the score comparisons pass but a change map fails, it is reported as sensitivity to the thresholds
  (one pixel can add or remove a whole patch) and does not stop the first yearly release; no tolerance changes. If a
  score comparison fails, the first yearly release waits until the cause is explained.
- Each check prints only its name and pass or fail. The measured values are kept in a local file that is not opened
  until the validation labels are committed.

**2026-12-11 - How the Hasdeo validation sample is drawn, labelled and scored (before the draw)**
- Inputs: the files of one pilot run, `pilot-2026-hasdeo-48653860770` at commit e5bb965 (the run whose maps passed the
  laptop / runner comparison), each checked against the release checksums and the run record; the older composite is
  the released Dec 2024 - Jan 2025 file. The LightGBM change map is made from the released LightGBM model on the two
  pilot composites with the same rule, valid mask and code as the U-Net map (1 ha only), on the same grid.
- Before any strata are made, the valid area of both change maps must be the same, it must equal the pixels valid in
  both composites, and no forest score may be missing inside it. Each point is the centre of a 10 m pixel.
- Distances between points: 100 m, except between two points of the same change stratum after that stratum's 50 m
  fallback (50 m), and between a point of 1a and a point of 1b (30 m). The draw goes through each stratum's pixels in
  a new random order and takes every pixel that keeps all distances; an attempt that falls short and is followed by
  another is dropped whole. 1a is topped up after 1b while its first points stay, at the distance 1a used; a top-up at
  100 m that falls short is redone at 50 m. If possible loss cannot take its points, it is merged into "other" with
  all its points. If stable forest or "other" cannot take its points, the draw stops without writing anything. The 80
  points are shuffled and numbered 1-80 with the same random generator.
- The draw prints only the planned numbers, the seed, the checksums of the two change maps and the file paths. The
  checksums of the key, the strata file and the sheet are recorded before labelling. The sampler never overwrites an
  earlier draw: a redraw gets the next draw number and its reason is written down, and the first draw is kept.
- The labelling page shows, per point, the undated Esri view and every single Sentinel-2 scene of both seasons from
  the public catalog (no pilot file). Before any image is read, the page's scene list for each season must equal the
  list the maps were made from; otherwise it stops. The page text for Dec 2025 - Jan 2026 is: "For Dec 2025-Jan 2026
  the Sentinel-2 chips decide. The Esri view is undated and may be older: use it for context only. If the chips cannot
  show the state, answer unsure."
- The scoring script is written and tested on made-up answers before labelling starts, and runs once after the labels
  are committed. A point is loss, not loss or undecided by the Phase-1 change rule. Strata without pixels take no
  part. Unsure bounds set every undecided point to loss and to not loss (pixel-weighted per stratum, estimate only).
  The least-favourable test result is computed only when the test runs. Producer's accuracy is given only when no
  stratum has fewer than 2 decided points and at least one decided point is loss. Confidence intervals are the
  estimate +- 1.96 standard errors, not clipped; Wilson intervals without continuity correction.

**2026-12-11 - Validation labels committed; the first yearly release is no longer refused**
- The answers for the 80 validation points (one labeller) were committed before any scoring. The answers file has
  sha256 48f1e7535e8f0a2c3a760e091c7e89a4d2df2efb01c1a1ea1ee099d79be182ad.
- As fixed above, one commit lifts the workflow's refusal of `audit-2026-hasdeo`; it changes no map, rule or
  statement. The pilot release `pilot-2026-hasdeo-48653860770` was published as a pre-release after the labels were
  committed.

**2026-12-12 - Use of the validation line (written after the validation was scored)**
- This block was written after the Hasdeo validation was scored (result: issue #1). It fixes only where the
  validation line goes and which runs get it; the wording and the numbers are as fixed above and as scored.
- The line is filled by the release code from `reference/hasdeo_large_dj2025_dj2026_9b_draw1_score.txt`, the
  scorer's printed output, kept byte-exact; the code checks the file's sha256, so a changed file stops the run.
- It goes into the Hasdeo change-layer statements right after the Phase-1 check, before the training-season line, in
  every Hasdeo run whose after season is Dec 2026-Jan 2027 or later. A re-run of Dec 2025-Jan 2026
  (`audit-2026-hasdeo-r2`, ...) keeps the statements of `audit-2026-hasdeo`: its after season is Dec 2025-Jan 2026,
  and its map may not be the measured file. Never for Singrauli.
- Restated, not new: the result was "supported", so a Hasdeo run for 2027 or later stops until the shared layer is
  built. If it is not ready by the 10 February run, that run stops with a failure issue, and the 2027 run is started
  by hand once the layer is in.

**2026-12-12 - Shared layer and the 2027 re-test (written after the validation was scored, before any Dec 2026-Jan
2027 image was downloaded or looked at)**
- This block was written after the Hasdeo validation was scored (result "supported", issue #1), before any Dec
  2026-Jan 2027 Sentinel-2 image was downloaded or looked at, and before any map or run of that season existed. It
  fixes how the shared layer above is made and shown, and a re-test of it on the Dec 2025-Jan 2026 -> Dec 2026-Jan
  2027 map. The shared-layer statement and the validation line are unchanged.
- Reported with the result, not part of the shared-layer statement: under the least favourable reading (undecided
  points counted against the test) the one-sided p is 0.3025, and 10 of the 20 points where only the U-Net maps
  change were undecided.

Which runs, what the layer is
- Hasdeo runs whose data-quality gate passed, whose after season is Dec 2026-Jan 2027 or later, with models-v2.
  Never Singrauli, never a re-run of Dec 2025-Jan 2026, never an insufficient-data release, never another model
  version. A dry run of such a season pair makes it too, on its synthetic inputs.
- The layer: 1 where both the U-Net 1 ha change map and a LightGBM 1 ha change map show change, 0 where the pixel is
  valid and not both, 255 where either composite has no valid data. Not filtered again, so it can hold pieces
  smaller than 1 ha (the same pixels as the "both models" stratum of the validation). The LightGBM change map uses
  the released LightGBM model on the two composites of the run, with the same change rule and valid mask as the U-Net
  map. The run stops unless the U-Net change map's no-data area equals the invalid pixels of the two composites.
- File `<region>_<before>_<after>_shared_change.tif` (uint8 Cloud-Optimized GeoTIFF, nearest-neighbour overviews,
  no-data 255), listed in the STAC change item and in SHA256SUMS; raster only, no polygons or chips (the patches stay
  the U-Net's). The summary table gets a row "Change shown by both models (U-Net and LightGBM 1 ha maps)" with its
  area in ha.
- The yearly run uses LightGBM only for this layer. Its forest scores are never written; its change map stays in the
  run's work folder and is not released; its sha256, the model file's sha256 and the LightGBM version go into
  run_manifest.json, so it can be rebuilt from the released composites and model.
- Before the composites are predicted, the run predicts the 4 parity fixture windows with the same LightGBM code and
  stops unless every pixel is within 1e-6 of the fixture values (differences in float64, no missing value), as fixed
  on 2026-12-10. The manifest records "pass" and the tolerance.

Statement and stops
- Where the shared-layer statement goes: in the summary, after the change-layer statements and before the forest
  layer, as "Shared layer (both models): " followed by the statement; in the release notes in the same order with
  the same label. Its numbers are filled by the release code from
  `reference/hasdeo_large_dj2025_dj2026_9b_draw1_score.txt` (sha256 checked); the run stops unless that file says
  "verdict: supported".
- The release code builds the layer and the statement before the refusal of Hasdeo runs for 2027 or later is
  lifted. Until then dry runs pass that refusal and real runs do not. One later commit lifts the refusal, after a dry
  run of Dec 2026-Jan 2027 has passed on the runner with the layer code. If that commit is not on the main branch by
  the 10 February 2027 run, that run stops with a failure issue and the 2027 run is started by hand after it.
- Dry runs (synthetic inputs, their own work folder, a `dryrun-<run id>` release deleted after the run) may run
  before 1 February of their year; real runs still start from 1 February.

Re-test on the 2027 map (fixed before any Dec 2026-Jan 2027 image was downloaded or looked at, and before any map or
run of that season existed)
- Map: the published `audit-2027-hasdeo` (the latest published re-run at the time of the draw). The result describes
  the drawn files by sha256; a re-run published after the draw changes nothing. From that release: the U-Net change
  map, the shared map and both forest score maps. Frame: pixels where the U-Net change map is not 255. Strata: both
  models (shared map 1), U-Net only (U-Net change 1, shared 0), stable forest, possible loss and other as in the
  validation above, from that release's forest scores.
- Sample, answers, estimates and test as in the validation above (same allocation, order, spacing, fallbacks,
  protocol, Stehman estimates, the "both models agree" test and its wording), seed 20261212; earlier season Dec
  2025-Jan 2026, later season Dec 2026-Jan 2027, the Sentinel-2 chips decide for the later season. Scope: "for the
  Hasdeo dj2026 -> dj2027 map of models-v2, one labeller". Drawn once and scored once; the answers are committed
  before scoring.
- Blindness by commitment: the map is public before labelling. Until the labels are committed the labeller opens no
  file, page, issue, comment or e-mail of `audit-2027-hasdeo`, no site page, run log or drift report, and receives
  no notifications from this repository; the labeller sees only the run's pass / fail status, the planned
  allocation, the seed and sha256 values, and the labelling page. Every result says "labelled after the map was
  public, blind by commitment".
- The result goes into a comment on the `audit-2027-hasdeo` issue. From the first Hasdeo run with after season Dec
  2027-Jan 2028 or later (models-v2), filled by code from the committed score file
  `reference/hasdeo_large_dj2026_dj2027_retest_draw1_score.txt`:
  - Change layer, after the validation line above: "Hasdeo validation of the Dec 2025-Jan 2026 -> Dec 2026-Jan 2027
    map (models-v2, 1-year interval, 80 stratified points, one labeller, labelled after the map was public, blind by
    commitment): user's accuracy {x}% (95% CI {a}-{b}); estimated loss {y} ha (95% CI {c}-{d}) against {z} ha
    mapped. Measured for that map only." Fields as scored; "not estimable" with bounds where needed.
  - "supported" or "consistent, not detected with this sample": the layer stays; after its statement: "Re-test on
    the Hasdeo Dec 2025-Jan 2026 -> Dec 2026-Jan 2027 map of models-v2 (no training season; one labeller, labelled
    after the map was public, blind by commitment): {verdict}; {k} of {n} decided points where both models map change
    were loss, against {k'} of {n'} where only the U-Net does (Fisher one-sided p = {p}; least favourable, undecided
    points counted against the test, p = {q}). Measured for that map only."
  - "does not support": the shared layer is no longer made; the change layer gets: "A layer of change shown by both
    the U-Net and LightGBM was published in audit-2027-hasdeo. A re-test on the Hasdeo Dec 2025-Jan 2026 -> Dec
    2026-Jan 2027 map did not support it ({k} of {n} against {k'} of {n'} decided points were loss; Fisher one-sided
    p = {p}), so it is no longer shown."
  - "not testable this year" or "no change mapped": the layer stays; after its statement: "Re-test on the Hasdeo Dec
    2025-Jan 2026 -> Dec 2026-Jan 2027 map of models-v2: {verdict}."
  - Not done: the layer stays; after its statement: "A planned re-test of this layer on the Dec 2025-Jan 2026 -> Dec
    2026-Jan 2027 map was not done: {reason}." and in the change layer: "A planned validation of the Dec 2026-Jan
    2027 map was not done: {reason}." Reasons: "insufficient data" (`audit-2027-hasdeo` has no maps), "the labels
    were not committed by 30 June 2027".
- If the 2027 run fails, the re-test uses `audit-2027-hasdeo` once it is published. The code for these lines lands
  before the February 2028 run; until then a Hasdeo run with after season Dec 2027-Jan 2028 or later stops.

**2026-12-21 - Site pictures: the project's own Sentinel-2 composites, display only (written after the results of
audit-2026-hasdeo were known)**
- Changes one thing: "no raster on the site" (2026-12-10, release workflow entry). From this entry the site may also
  show pictures made from the files listed here, as map, close-up, still or share image. The point pictures and patch
  chips already on the site stay. No map, model, threshold, sample, label, score or statement changes, and no result is
  computed from these pictures.
- Files: `hasdeo_large_t2_composite.tif` (composites-v1, sha256
  0538d8a30a07c8d5fd46b69ee8d720c573f9cfeb84cb1778505975015d0d4a50), `hasdeo_large_dj2026_composite.tif`
  (audit-2026-hasdeo, sha256 14ab462880e7ffbfefcd46f2b50182b83094749991da368e74a6de0084e4c063) and
  `singrauli_t2_composite.tif` (composites-v1, sha256
  472a0ddb613bb24cb08f1762320bc0dfceed7ee1eefeaf87ae84e5c0a58e3271). Shown only inside their own outlines.
- Elevation is the one third-party exception: Copernicus DEM GLO-30 (tile names and sha256 listed with the pictures),
  only for the shape of the ground, drawn with 2x height, which the page states.
- The script that makes them checks every sha256 first and stops if one differs. The pictures are resampled for the
  web with one fixed contrast and colour setting per region and version (natural: red, green, blue; false colour:
  near-infrared, red, green), the same for every season shown of that region. No sharpening, no local retouching, no
  filling of missing pixels. They are lossy copies for viewing, listed with their own sha256; the released files stay
  the data.
- Still not on the site as a raster: forest scores, change maps, count layers or any other model output; Esri or other
  third-party imagery. Change is drawn only from the published patch polygons.
- The page names the winter of every picture shown and whether it is natural colour or false colour (near-infrared),
  says that these are pictures and not model output, and carries the credit lines.
- The pictures are fixed to these files. A later season needs a new entry. The yearly job makes no such pictures; a
  site rebuild only copies the committed files.
