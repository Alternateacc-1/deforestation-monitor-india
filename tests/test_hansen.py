"""Within-30-m test and patch matching for the Hansen comparison, on tiny grids worked out by hand (30 m = 3 px)."""

import numpy as np

from defmon.hansen import DISK, hansen_mask, measures, near, patch_match, share


def test_disk_has_29_pixels():
    # offsets with dx^2 + dy^2 <= 9: 7 (dx 0) + 2 x 5 (dx +-1) + 2 x 5 (dx +-2) + 2 x 1 (dx +-3) = 29
    assert DISK.shape == (7, 7) and DISK.sum() == 29


def test_near_by_hand():
    m = np.zeros((9, 9), bool)
    m[4, 4] = True
    n = near(m)
    assert n[4, 7] and n[1, 4]  # (0, 3) px = 30 m: within
    assert n[6, 6]  # (2, 2) px = 28.3 m: within
    assert not n[6, 7]  # (2, 3) px = 36.1 m: not within
    assert not n[7, 5]  # (3, 1) px = 31.6 m: not within
    assert n.sum() == 29


def test_near_does_not_wrap_at_the_edge():
    m = np.zeros((9, 9), bool)
    m[0, 0] = True
    n = near(m)
    assert not n[8, 0] and not n[0, 8]  # nothing wraps round to the far side
    assert n.sum() == 11  # the quarter disk inside the grid: offsets (0..3, 0..3) with dx^2 + dy^2 <= 9


def test_patch_match_by_hand():
    a = np.zeros((10, 10), bool)
    a[1:3, 1:3] = True  # patch 1: 4 px
    a[7, 7] = a[8, 8] = a[9, 9] = True  # patch 2: 3 px, diagonal = one 8-connected patch
    b = np.zeros((10, 10), bool)
    b[1, 5] = True  # 3 px right of a[1, 2]: patch 1 is within 30 m, patch 2 is not
    # (patches, their px, matched patches, their px)
    assert patch_match(a, near(b), 1) == (2, 7, 1, 4)
    assert patch_match(a, near(b), 4) == (1, 4, 1, 4)  # patch 2 (3 px) is below the minimum
    b[3, 9] = True  # nearest patch-2 pixel a[7, 7] is (4, 2) px = 44.7 m away: still not within
    assert patch_match(a, near(b), 1) == (2, 7, 1, 4)


def test_measures_by_hand():
    # the dry-run case: map patches rows 20-39 x cols 20-39 (400 px) and rows 100-119 x cols 150-159 (200 px),
    # Hansen patch rows 22-41 x cols 37-56 (400 px). Map px near Hansen: rows 22-39 need col >= 34 (6 x 18 = 108),
    # rows 20 / 21 are 2 / 1 rows above Hansen so col >= 35 (5 + 5) -> 118. Hansen px near map: the same by symmetry.
    a = np.zeros((200, 200), bool)
    a[20:40, 20:40] = True
    a[100:120, 150:160] = True
    h = np.zeros((200, 200), bool)
    h[22:42, 37:57] = True
    assert measures(a, h) == (118, 600, 118, 400)
    assert measures(a[:, ::-1], h) == (0, 600, 0, 400)  # mirrored map: nothing within 30 m


def test_share_with_nothing_to_count():
    assert share(0, 0) == "0 / 0 px = -"
    assert share(150, 600) == "150 / 600 px (1.5 / 6.0 ha) = 25.0%"


def test_hansen_mask_boundaries():
    lossyear = np.array([0, 23, 23, 24, 25, 10])
    treecover = np.array([50, 9, 10, 50, 50, 50])
    # lossyear 0 never counts; treecover 9 drops out with tc10, 10 stays
    assert hansen_mask(lossyear, treecover, [23, 24], True).tolist() == [False, False, True, True, False, False]
    assert hansen_mask(lossyear, treecover, [23, 24], False).tolist() == [False, True, True, True, False, False]
