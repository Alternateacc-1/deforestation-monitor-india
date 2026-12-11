# Changelog

## 2026-12-12

First yearly release and the Hasdeo validation.

- Yearly pipeline: Docker image, data-quality gate, drift report, release workflow (draft, every file, publish) and
  the map site.
- Pilot run `pilot-2026-hasdeo-48653860770` published as a pre-release; first yearly release `audit-2026-hasdeo`
  (Dec 2024-Jan 2025 -> Dec 2025-Jan 2026) with its audit issue.
- Hasdeo validation of that change map (80 points, one labeller, pre-registered, scored once): files in `reference/`,
  result in issue #1.
- The yearly Hasdeo statements get the validation line from the first run of Dec 2026-Jan 2027 on (those runs wait for
  the shared layer); the model card names the one measured map.

## 0.1.0 - 2026-12-09

First public release: Phase 1 code, reference points and pre-registered rules.

- Sentinel-2 dry-season composites, Dynamic World + WorldCover labels, honest and leaky splits, block CV.
- U-Net, LightGBM and NDVI-threshold models; forest maps for Hasdeo (out-of-fold) and Singrauli (held out).
- Stratified reference samples with Stehman (2014) estimates: forest-map accuracy in both regions, Hasdeo
  forest-loss area and change-map accuracy, a descriptive Hansen GFC comparison.
