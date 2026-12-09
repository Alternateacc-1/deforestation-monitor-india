# Reference points (hand labels)

All answers were given by one labeller (the author). For each point the labeller saw Sentinel-2 chips of the season
and an undated Esri World Imagery view (viewed only, never stored); answers are forest / non-forest / unsure.
"Unsure" is an answer, not a missing value: estimates use decided points, with bounds that count unsure points as
all right / all wrong.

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
