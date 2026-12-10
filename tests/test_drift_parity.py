"""Drift numbers on real reflectance: this machine against the laptop.

The input drift of the 4 parity fixture windows against train_stats_v2.json was computed once on the laptop and
saved in tests/data/drift_parity_v2.json. Here it is computed again. Counts and the outside share must be equal;
mean, mean shift and PSI may differ only by float rounding (relative 1e-9), as pre-registered.
To make the reference again (src on PYTHONPATH): python tests/test_drift_parity.py <folder with the models-v2 files>
Needs MODEL_DIR with the downloaded models-v2 files (tests.yml downloads them).
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from defmon import predict as P

REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / "tests" / "data" / "drift_parity_v2.json"
FIXTURES = "parity_fixtures_v2.npz"


def drift_of_fixtures(folder):
    """band_drift of each band over the 4 fixture windows (all pixels valid), as the drift report computes it."""
    spec = importlib.util.spec_from_file_location("drift_report", REPO / "scripts" / "data" / "drift_report.py")
    dr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dr)
    stats = dr.load_train_stats(folder)  # sha256-checked
    P.verify_files(folder, [FIXTURES])
    with np.load(folder / FIXTURES) as z:
        inputs = z["inputs"]
    return {
        b: dr.band_drift(inputs[:, i].reshape(-1).astype("float64"), stats["bands"][b])
        for i, b in enumerate(P.FILE_BANDS)
    }


def test_drift_matches_the_laptop():
    if not os.environ.get("MODEL_DIR"):
        pytest.skip("MODEL_DIR not set")
    laptop = json.loads(REFERENCE.read_text())
    here = drift_of_fixtures(P.model_dir())
    assert list(here) == list(laptop) == P.FILE_BANDS
    for band, d in here.items():
        ref = laptop[band]
        assert d["n"] == ref["n"] and d["bin_counts"] == ref["bin_counts"], band
        assert d["outside_1_99"] == ref["outside_1_99"], band  # count / n over the same n, so exact
        for key in ["mean", "mean_shift_std", "psi"]:
            assert abs(d[key] - ref[key]) <= 1e-9 * max(abs(ref[key]), 1e-3), (band, key)


if __name__ == "__main__":
    REFERENCE.parent.mkdir(exist_ok=True)
    REFERENCE.write_text(json.dumps(drift_of_fixtures(Path(sys.argv[1])), indent=1) + "\n")
    print(f"saved {REFERENCE}")
