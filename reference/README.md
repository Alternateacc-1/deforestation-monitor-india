# Reference points (hand labels)

All answers were given by one labeller (the author). For each point the labeller saw Sentinel-2 chips of the season
and an undated Esri World Imagery view (viewed only, not redistributed); answers are forest / non-forest / unsure.
"Unsure" is an answer, not a missing value: estimates use decided points, with bounds that count undecided points
as all right / all wrong (forest points) or as all loss / all not loss (change points).

- `*_key.csv` - point keys (the stratum or label class each point was drawn from, coordinates) used for scoring, kept apart from the labelling sheet until scoring.
- `*_labelled.csv` - the answers as downloaded from the labelling page. The column `ge_image_date` (where present)
  holds the date of the Sentinel-2 chip the labeller relied on. The page's protocol also asks for a dated Google Earth
  Pro image; that step was not done for any point (a stated deviation, see `docs/PREREGISTRATION.md`), so the page
  text is kept as it was when the points were labelled.
- `singrauli_t2_refpoints_merged.csv` - the scored Singrauli answers: `singrauli_t2_refpoints_to_label_labelled.csv`
  with the rows of the 5 re-checked points replaced by their rows in `singrauli_t2_recheck5_labelled.csv` (answer and
  date; rule fixed before scoring). `tests/test_reference.py` rebuilds it.
- `*_strata.json` - stratum pixel counts and the hash of the map the sample was drawn from.
- `SHA256SUMS` - check with `sha256sum -c SHA256SUMS` (the files are stored byte-exact, see `.gitattributes`).
- `hasdeo_large_dj2025_dj2026_9b_draw1_*` - the Hasdeo validation of the Dec 2024-Jan 2025 -> Dec 2025-Jan 2026 change
  map of the pilot run `pilot-2026-hasdeo-48653860770` (the same change map file as in release `audit-2026-hasdeo`):
  key (point, stratum, pixel and coordinates; strata 1a / 1b say whether the LightGBM model also maps change there),
  strata file, answers (seasons t1 = Dec 2024-Jan 2025, t2 = Dec 2025-Jan 2026; no Google Earth, no date column), the
  scored points (`ref`: 1.0 loss, 0.0 not loss, empty undecided; `small`: the labeller ticked "small clearing",
  clearly < ~1 ha, which scores a forest -> non-forest answer as not loss; no point was ticked) and `_score.txt`, the
  scorer's printed output (scored once, at commit 2806e33; only its last two lines, a blank line and one naming a
  local file, are left out). Rules: `docs/PREREGISTRATION.md` (2026-12-10 and 2026-12-11). Result and the comparison
  with the release: [issue #1](https://github.com/Alternateacc-1/deforestation-monitor-india/issues/1). Added after
  the score: the producer's accuracy CI has zero width because none of the 27 decided points outside mapped
  change was loss; no omission was seen in this sample, which does not show there is none.
