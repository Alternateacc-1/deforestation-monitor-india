# Changelog

## Unreleased

Shared U-Net + LightGBM layer for the Hasdeo runs from Dec 2026-Jan 2027.

- New release file `<region>_<before>_<after>_shared_change.tif`: the pixels where the U-Net and LightGBM 1 ha
  change maps both show change, with its statement in the summary and the notes. The statement's numbers come
  from the scored validation file in `reference/`; LightGBM is checked against the parity fixtures in every run
  that makes the layer.
- Dry runs can start before 1 February. The Hasdeo pilot and audit runs of 2027 are no longer refused, after a dry
  run of the shared layer passed on the runner.
- Model registry `models/registry.json` and its page `models/README.md`: which model, map and files are behind each
  result in `docs/RESULTS.md`. The tests check it against the committed hash lists, `release-check.yml` against the
  releases; the site's technical notes link to it.
- README rewritten for a first-time reader (headline, the site link, new figures, a table of where to check each
  claim); the run rules, planned studies and repository map moved to `docs/PIPELINE.md`. The site ends with links to
  the code, the maps and the hand labels.
- Pre-registered re-test of the published Dec 2026-Jan 2027 map; Hasdeo runs from Dec 2027-Jan 2028 wait for its
  lines.

## 2026-12-12

First yearly release and the Hasdeo validation.

- Yearly pipeline: Docker image, data-quality gate, drift report, release workflow (draft, every file, publish) and
  the map site.
- Pilot run `pilot-2026-hasdeo-48653860770` published as a pre-release; first yearly release `audit-2026-hasdeo`
  (Dec 2024-Jan 2025 -> Dec 2025-Jan 2026) with its audit issue.
- Hasdeo validation of that change map (80 points, one labeller, pre-registered, scored once): files in `reference/`,
  result in [issue #1](https://github.com/Alternateacc-1/deforestation-monitor-india/issues/1).
- The yearly Hasdeo statements get the validation line from the first run of Dec 2026-Jan 2027 on (those runs wait for
  the shared layer); the model card names the one measured map.

## 0.1.0 - 2026-12-09

First public release: Phase 1 code, reference points and pre-registered rules.

- Sentinel-2 dry-season composites, Dynamic World + WorldCover labels, honest and leaky splits, block CV.
- U-Net, LightGBM and NDVI-threshold models; forest maps for Hasdeo (out-of-fold) and Singrauli (held out).
- Stratified reference samples with Stehman (2014) estimates: forest-map accuracy in both regions, Hasdeo
  forest-loss area and change-map accuracy, a descriptive Hansen GFC comparison.
