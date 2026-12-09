# Datasheet: composites-v1

Sentinel-2 dry-season composites published as the GitHub release `composites-v1`. Every number names its source: a
script, a configuration file or a manifest in this repository.

## Why it exists

- The models in `models-v2` were trained on the two Hasdeo composites (see `MODEL_CARD.md`). Publishing them lets
  anyone check the training statistics and rerun the models on the same input.
- The yearly change map compares a new season with the previous one. The first yearly run takes its "before"
  composite from here (sha256 checked) instead of downloading and rebuilding it.
- The Singrauli 2024-25 composite is the "before" composite for a later Singrauli change layer. The Singrauli
  2022-23 composite is not included, because no yearly step needs it.

## Contents

| file | area | season | grid (`configs/aois.yaml`) |
|---|---|---|---|
| `hasdeo_large_t1_composite.tif` | Hasdeo Arand, 28.16 x 28.16 km | 1 Dec 2022 - 31 Jan 2023 | EPSG:32644, left 672070, top 2540810, 2816 x 2816 px, 10 m |
| `hasdeo_large_t2_composite.tif` | Hasdeo Arand, same grid | 1 Dec 2024 - 31 Jan 2025 | same |
| `singrauli_t2_composite.tif` | Singrauli, 28.16 x 28.16 km | 1 Dec 2024 - 31 Jan 2025 | EPSG:32644, left 632000, top 2678240, 2816 x 2816 px, 10 m |
| `SHA256SUMS` | sha256 of the 3 files | | |

Each file is a cloud-optimised GeoTIFF with 6 float32 bands, named in the file: blue, green, red, nir, swir16,
swir22 (Sentinel-2 B02, B03, B04, B08, B11, B12). Values are surface reflectance; NaN means no valid observation in
the season. How many Hasdeo pixels are NaN is recorded per file in `train_stats_v2.json` (`pixels`, release
`models-v2`).

## How it was made

`scripts/data/fetch_composite.py`, with the settings in `configs/aois.yaml`:

1. Search the Earth Search STAC API, collection `sentinel-2-c1-l2a`, for the season dates, cloud cover below 40% and
   the area's Sentinel-2 tile (44QPL for Hasdeo, 44QPM for Singrauli); keep only items whose footprint contains the
   whole grid (`src/defmon/s2_items.py`). This gave 10 items per area and season, all from relative orbit 119; the
   item ids are listed in `docs/manifest_hasdeo_large.json` and `docs/manifest_singrauli.json`.
2. Load the 6 bands and the scene classification (SCL) onto the grid at 10 m with nearest resampling, so the 20 m
   bands and SCL classes are copied, not blended; items from the same day are merged.
3. Keep a pixel only where SCL is 4, 5 or 6 (vegetation, not vegetated, water) and the raw value is not 0 (no data).
4. Convert to reflectance with the scale and offset read from each item's metadata; the script stops if the items
   disagree.
5. Take the per-pixel median over the season's scenes, skipping masked values.

## Checking a download

- md5 at the time the files were made: `data_files_md5` in `docs/manifest_hasdeo_large.json` and
  `docs/manifest_singrauli.json`.
- sha256 of the published files: `models/composites-v1.sha256` in this repository (the same lines as the release's
  `SHA256SUMS`). The files were uploaded unchanged, so both checks pass on the same bytes.

## Uses and limits

- Made for the forest models and the yearly change layer of this project. Any other use should read the limits
  below first.
- A median composite mixes dates within the season, so a pixel's value has no single acquisition date.
- The SCL mask can miss thin cloud, haze and cloud shadow; no correction beyond the L2A processing was applied (for
  example no BRDF / view-angle normalisation).
- The training labels (from Dynamic World and ESA WorldCover, `scripts/data/build_labels.py`) are not part of this
  release; they can be rebuilt with the scripts and an Earth Engine account. The hand-labelled reference points are
  in `reference/`.

## Licence and credit

CC BY 4.0 (`LICENSE-outputs.md`). Contains modified Copernicus Sentinel data 2022-2025; see `DATA_ATTRIBUTION.md`.

## Maintenance

Releases are immutable: these files never change. A newer season comes as a new release with its own tag; a tag is
never reused.
