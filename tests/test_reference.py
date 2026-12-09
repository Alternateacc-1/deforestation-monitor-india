"""Published reference files: the scored Singrauli answers = first pass with the 5 re-checked rows replaced."""

from pathlib import Path

import pandas as pd

REF = Path(__file__).resolve().parents[1] / "reference"


def read(name: str) -> pd.DataFrame:
    # as text, so dates and blanks compare exactly
    return pd.read_csv(REF / name, dtype=str, keep_default_na=False)


def test_singrauli_merge_rebuilds_the_scored_answers():
    first = read("singrauli_t2_refpoints_to_label_labelled.csv").set_index("point_id")
    recheck = read("singrauli_t2_recheck5_labelled.csv").set_index("point_id")
    assert len(recheck) == 5 and recheck.index.isin(first.index).all()
    first.loc[recheck.index] = recheck  # re-check answer and date replace the first ones
    assert first.reset_index().equals(read("singrauli_t2_refpoints_merged.csv"))
