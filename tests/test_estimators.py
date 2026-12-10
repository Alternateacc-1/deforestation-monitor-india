"""Stehman (2014) estimators and the Holm step-down on small cases worked out by hand, plus a grid check of the
Singrauli maps.

The grid check is skipped when the data is not on this machine.
"""

import numpy as np
import pytest

from defmon.estimators import holm, loss_area_ha, stehman
from defmon.paths import ROOT

# two strata: stratum 1 has 100 pixels and 4 points, stratum 0 has 300 pixels and 5 points
N_H = {1: 100, 0: 300}
H = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0])
Y = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1], dtype=float)  # 1 = map right at that point


def test_overall_accuracy_by_hand():
    # estimate = sum W_h * mean_h = 0.25 * 0.75 + 0.75 * 0.8 = 0.7875
    # variance = sum W_h^2 (1 - n_h / N_h) s_h^2 / n_h, s_h^2 with ddof 1: 0.25 and 0.2
    #          = 0.0625 * 0.96 * 0.25 / 4 + 0.5625 * (1 - 5 / 300) * 0.2 / 5 = 0.00375 + 0.022125
    est, se = stehman(Y, None, H, N_H)
    assert est == pytest.approx(0.7875)
    assert se == pytest.approx(np.sqrt(0.00375 + 0.022125))


def test_ratio_with_x_all_ones_equals_overall():
    # the ratio estimator with x = 1 everywhere is the overall mean, with the same SE
    est, se = stehman(Y, None, H, N_H)
    est_r, se_r = stehman(Y, np.ones_like(Y), H, N_H)
    assert est_r == pytest.approx(est)
    assert se_r == pytest.approx(se)


def test_ratio_estimate_by_hand():
    # user's accuracy style: x = 1 where the map says forest, y = 1 where map and reference both say forest
    x = np.array([1, 1, 1, 1, 0, 1, 0, 0, 1], dtype=float)
    y = np.array([1, 1, 0, 1, 0, 1, 0, 0, 0], dtype=float)
    # R = (100 * 3/4 + 300 * 1/5) / (100 * 4/4 + 300 * 2/5) = 135 / 220
    est, se = stehman(y, x, H, N_H)
    assert est == pytest.approx(135 / 220)
    assert se > 0


def test_perfect_map_has_zero_se():
    est, se = stehman(np.ones(9), None, H, N_H)
    assert est == pytest.approx(1.0)
    assert se == pytest.approx(0.0)


@pytest.mark.parametrize("n_left", [0, 1])
def test_stratum_with_fewer_than_2_points_stops(n_left):
    # empty-stratum rule: a stratum with 0 or 1 points must raise, not be skipped
    keep = np.r_[np.arange(n_left), np.arange(4, 9)]  # stratum 1 keeps n_left of its 4 points
    with pytest.raises(ValueError, match="at least 2"):
        stehman(Y[keep], None, H[keep], N_H)
    with pytest.raises(ValueError, match="at least 2"):
        stehman(Y[keep], np.ones(len(keep)), H[keep], N_H)


def test_two_points_per_stratum_is_enough():
    keep = np.array([0, 1, 4, 5])
    est, se = stehman(Y[keep], None, H[keep], N_H)
    assert est == pytest.approx(0.25 * 1.0 + 0.75 * 0.5)
    assert np.isfinite(se)


def test_loss_area_by_hand():
    # change stratum 400 px (4 points, 3 loss), stable stratum 9,600 px (5 points, 1 loss); 10 m px = 0.01 ha -> 100 ha
    # p = (400 * 3/4 + 9600 * 1/5) / 10000 = 0.222 -> 22.2 ha
    # var p = 0.04^2 (1 - 4/400) 0.25 / 4 + 0.96^2 (1 - 5/9600) 0.2 / 5 (s^2 with ddof 1: 0.25 and 0.2)
    h = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2])
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1], dtype=float)
    area, se = loss_area_ha(y, h, {1: 400, 2: 9600}, 0.01)
    assert area == pytest.approx(22.2)
    assert se == pytest.approx(100 * np.sqrt(0.0016 * 0.99 * 0.25 / 4 + 0.9216 * (1 - 5 / 9600) * 0.2 / 5))


def test_holm_by_hand():
    # sorted: 0.01 x 3 = 0.03, 0.01 <= 0.05 / 3 -> rejected; 0.03 x 2 = 0.06, 0.03 > 0.05 / 2 -> stop here;
    # 0.04 x 1 = 0.04, but the running max keeps 0.06 and nothing after the stop is rejected
    adjusted, reject = holm([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert reject.tolist() == [True, False, False]


def test_holm_all_rejected_and_boundary():
    adjusted, reject = holm([0.001, 0.02, 0.01])  # 0.003, 0.02, 0.02: each at or under its limit
    assert adjusted == pytest.approx([0.003, 0.02, 0.02]) and reject.all()
    assert holm([0.025, 0.05])[1].all()  # exactly at alpha / (m - k) is still rejected


def test_holm_stops_at_the_first_failure():
    # 0.03 > 0.05 / 2, so 0.04 is not rejected although it is below 0.05
    adjusted, reject = holm([0.03, 0.04])
    assert adjusted == pytest.approx([0.06, 0.06]) and not reject.any()


def test_holm_clamps_at_1_and_handles_ties():
    assert holm([0.6, 0.7])[0].tolist() == [1.0, 1.0]
    adjusted, reject = holm([0.02, 0.5, 0.02])  # tie: 0.02 x 3 = 0.06 > alpha already, then 0.02 x 2, 0.5 x 1
    assert adjusted == pytest.approx([0.06, 0.5, 0.06]) and not reject.any()
    adjusted, reject = holm([0.01, 0.01])
    assert adjusted == pytest.approx([0.02, 0.02]) and reject.all()


def test_singrauli_maps_share_the_composite_grid():
    rasterio = pytest.importorskip("rasterio")
    comp = ROOT / "data" / "singrauli_t2_composite.tif"
    maps = sorted((ROOT / "outputs" / "singrauli").glob("singrauli_t*_*.tif"))
    if not comp.exists() or not maps:
        pytest.skip("Singrauli data not on this machine")
    with rasterio.open(comp) as c:
        grid = (c.crs, c.transform, c.shape)
    for m in maps:
        with rasterio.open(m) as src:
            assert (src.crs, src.transform, src.shape) == grid, m.name
