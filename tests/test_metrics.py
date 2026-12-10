"""metrics.scores against scikit-learn on random maps with ignore pixels, and the NaN rule for an empty class."""

import math

import numpy as np
import pytest
from sklearn import metrics as skm

from defmon.metrics import counts, scores


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scores_match_sklearn(seed):
    rng = np.random.default_rng(seed)
    label = rng.choice([0, 1, 255], size=(64, 64), p=[0.4, 0.4, 0.2]).astype("uint8")
    pred = rng.integers(0, 2, size=(64, 64))
    s = scores(counts(pred, label))
    # sklearn gets only the labelled pixels, as counts() keeps them
    t, p = label[label != 255].astype(int), pred[label != 255]
    assert s["pixels"] == t.size
    assert s["f1_forest"] == pytest.approx(skm.f1_score(t, p, pos_label=1))
    assert s["f1_nonforest"] == pytest.approx(skm.f1_score(t, p, pos_label=0))
    assert s["iou_forest"] == pytest.approx(skm.jaccard_score(t, p, pos_label=1))
    assert s["iou_nonforest"] == pytest.approx(skm.jaccard_score(t, p, pos_label=0))
    assert s["miou"] == pytest.approx(skm.jaccard_score(t, p, average="macro"))
    assert s["recall_forest"] == pytest.approx(skm.recall_score(t, p, pos_label=1))
    assert s["recall_nonforest"] == pytest.approx(skm.recall_score(t, p, pos_label=0))
    assert s["overall_acc"] == pytest.approx(skm.accuracy_score(t, p))
    assert s["balanced_acc"] == pytest.approx(skm.balanced_accuracy_score(t, p))


def test_empty_class_gives_nan():
    # no forest in the labels or the map: forest F1, IoU and recall are undefined (NaN here; sklearn would say 0)
    s = scores({"tp": 0, "fp": 0, "fn": 0, "tn": 5})
    assert math.isnan(s["f1_forest"]) and math.isnan(s["iou_forest"]) and math.isnan(s["recall_forest"])
    assert s["f1_nonforest"] == 1.0 and s["overall_acc"] == 1.0 and math.isnan(s["miou"])
