# Deforestation Monitor India

[![tests](https://github.com/Alternateacc-1/deforestation-monitor-india/actions/workflows/tests.yml/badge.svg)](https://github.com/Alternateacc-1/deforestation-monitor-india/actions/workflows/tests.yml)
[![licence: MIT code, CC BY 4.0 outputs](https://img.shields.io/badge/licence-MIT%20code%2C%20CC%20BY%204.0%20outputs-blue)](LICENSE-outputs.md)

**A forest map that looked almost perfect, until I checked it by hand.**

**[See the map and the hand check on the project site](https://alternateacc-1.github.io/deforestation-monitor-india/)**

Hasdeo Arand is a forest in central India's coal belt. I trained a model to map it from free satellite pictures, and
built a pipeline that is scheduled to look for lost tree cover there once a year.

![The same 4 x 4 km of Hasdeo Arand in winter 2024-25 and winter 2025-26, natural colour, with the detected canopy change outlined in yellow](docs/img/hero.jpg)

*The same 4 x 4 km, one winter apart. Yellow is the change the model's map detected, not confirmed loss. I chose this
crop to show change, so it is not representative of the whole area. Contains modified Copernicus Sentinel data 2024-2026.*

## What it does

It maps forest at 10 m from Sentinel-2 pictures in two coal-belt areas: Hasdeo Arand, where the model was trained, and
Singrauli, which it never saw in training. In Hasdeo it also compares one winter with the next and marks where tree
cover seems to have gone. It does not say who caused a change or whether it was legal.

## Key findings

**The near-perfect score did not survive a hand check.** The model scored 0.9989 out of 1 against labels made
automatically from other maps. Against points I labelled by hand, its estimated accuracy was 77.0% in Hasdeo and 86.2%
in Singrauli.

**A simple greenness rule did about as well.** One threshold on a vegetation index (NDVI) reached 79.7% and 83.0%. With
this many points, I could not detect a difference.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/evaluation_gap_dark.png">
  <img alt="Estimated overall accuracy against hand-labelled points with 1 SE: Hasdeo U-Net 77.0% (SE 4.8), LightGBM 79.7% (SE 4.8), NDVI threshold 79.7% (SE 4.8); Singrauli U-Net 86.2% (SE 4.1), LightGBM 87.1% (SE 4.0), NDVI threshold 83.0% (SE 4.7). The three methods overlap in both regions." src="docs/img/evaluation_gap.png">
</picture>

**Most of the change on the first yearly map was forest loss:** an estimated 93.5% of the marked area. That map is
in-sample, because its earlier winter was also used in training. An earlier two-year map, made with other models, got
53.8%. These are two different maps, not an improvement.

**Change that two models agree on was more often loss.** At points I could decide, it was loss at 19 of 19 where both
models marked change, and at 7 of 10 where only the main one did (10 more points there were too unclear).
I wrote this test down before labelling the points, and it supported the pattern, so from 2027 the yearly release adds a
layer that shows where both agree.

## What happens every February

```mermaid
flowchart LR
  A["10 February"] --> B["One clear picture<br/>of the past winter"]
  B --> C{"Clear enough?"}
  C -- "yes" --> D["Map the forest, compare with<br/>the last published winter"]
  D --> E["Publish the maps<br/>and all checks"]
  C -- "no" --> F["Publish the checks,<br/>no map"]
```

GitHub Actions combines the cloud-free December and January pictures into one and checks its quality. If it passes, the
model maps the forest and marks changes of at least 1 ha since the last published winter. The results are published as
a GitHub release with SHA-256 fingerprints, so anyone can check that a file is unchanged. If a run hits an error, it
stops and opens an issue that says so. The exact rules are in [docs/PIPELINE.md](docs/PIPELINE.md).

## Open the map yourself

Download the change map (`.tif`) and the patches (`.geojson`) from the
[first yearly release](https://github.com/Alternateacc-1/deforestation-monitor-india/releases/tag/audit-2026-hasdeo) and
open both in [QGIS](https://qgis.org), which is free. In the change map, 1 is detected change, 0 is no change detected
and 255 is no data.

To check the files, run the tests or rebuild a result, follow [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Check my work

| If you doubt that... | look at |
|---|---|
| the model scored 0.9989 on automatic labels | [the saved scores](docs/metrics_strip_cv_v2.csv), row `unet / cv_all / pooled / all` |
| it got 77.0% and 86.2% by hand | [my answers for every point](reference/README.md) and [the scoring script for each result](docs/RESULTS.md#all-phase-1-results) |
| 93.5% of the marked change was loss, and 19 of 19 against 7 of 10 | [the scorer's full output](reference/hasdeo_large_dj2025_dj2026_9b_draw1_score.txt) |
| the rules came before the results | [the dated rules and every deviation](docs/PREREGISTRATION.md) |
| these are the files behind the results | [the model registry](models/README.md), checked against the releases by [this workflow](.github/workflows/release-check.yml) |

Every result, with its intervals and caveats, is in [docs/RESULTS.md](docs/RESULTS.md).

## Before you use the numbers

- **One person labelled every point: me.** I knew what was being tested, the high-resolution pictures I used (Esri
  World Imagery) have no dates, and many points were too unclear to decide.
- **Each accuracy belongs to one map.** Maps of other years and places have not been measured.
- **Marked area is not the same as lost area.** The map can mark too much, and it can miss loss.
- **The model never trained on mixed or edge pixels,** because the automatic labels skip them.

## About this project

The questions, data choices, evaluation design and every pre-registered rule are mine, and I labelled all reference
points. The public history starts on 9 Dec 2026; earlier work is in a private log, and its dated rules are in
[docs/PREREGISTRATION.md](docs/PREREGISTRATION.md).

Made with Python, PyTorch, LightGBM, Docker and GitHub Actions. More: [model card](MODEL_CARD.md) ·
[planned studies](docs/PIPELINE.md#future-work) · [repository map](docs/PIPELINE.md#repository-map).

Code: [MIT](LICENSE). Maps and other outputs: [CC BY 4.0](LICENSE-outputs.md). Data credits:
[DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md). To cite this work: [CITATION.cff](CITATION.cff).
