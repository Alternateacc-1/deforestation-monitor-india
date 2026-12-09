"""The released models-v2 files: hash-check and load them, then run them once on a fixture window.

Runs only when MODEL_DIR points at a folder with the downloaded release files (see release-check.yml).
"""

import os

import numpy as np
import pytest

from defmon import predict as P

pytestmark = pytest.mark.skipif(not os.environ.get("MODEL_DIR"), reason="MODEL_DIR not set")


def test_released_models_load_and_run():
    stats = P.load_stats(P.model_dir())
    members = stats["unet"]["ensemble"]["members"]
    models = P.release_models(members + ["lgbm_all_v2", "ndvi_all_v2"])  # stops on any sha256 mismatch

    # one fixture window as input; only the shape and range are checked here
    window = np.load(P.model_dir() / "parity_fixtures_v2.npz")["inputs"][0]
    device = P.pick_device()
    for name in members:
        unet = P.load_unet(models[name]["path"], device)
        prob = P.unet_prob(window, unet, models[name]["mean"], models[name]["std"], device)
        assert prob.shape == window.shape[1:] and np.nanmin(prob) >= 0 and np.nanmax(prob) <= 1
    prob = P.lgbm_prob(window, models["lgbm_all_v2"]["path"])
    assert prob.shape == window.shape[1:] and np.nanmin(prob) >= 0 and np.nanmax(prob) <= 1
