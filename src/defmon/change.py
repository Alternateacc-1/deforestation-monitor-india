"""The canopy-change rule, shared by the Phase 1 change map and the yearly run.

Rule: P(before) >= 0.75 and P(after) <= 0.25 (forest probabilities), then a 3 x 3 opening, then 8-connected patches
of at least 100 px (1 ha at 10 m). A 50 px (0.5 ha) map is a sensitivity map only.
"""

import numpy as np
from scipy.ndimage import binary_opening, label

P_BEFORE, P_AFTER = 0.75, 0.25  # candidate thresholds
MIN_PX = 100  # 1 ha at 10 m
MIN_PX_SENS = 50  # 0.5 ha, sensitivity map only
EIGHT = np.ones((3, 3), bool)  # 3 x 3 square: the opening and the 8-connected patches
NODATA = 255  # yearly change maps: pixel without valid data in one of the two composites


def candidates(p_before, p_after, valid=None):
    """Candidate change pixels. `valid` (yearly run only): pixels outside it are never candidates.

    NaN probabilities are never candidates (NaN comparisons are False).
    """
    cand = (p_before >= P_BEFORE) & (p_after <= P_AFTER)
    if valid is not None:
        cand &= valid
    return cand


def loss_map(cand, min_px):
    """3 x 3 opening (outside the grid counts as not candidate), then drop 8-connected patches smaller than min_px.

    Returns the kept pixels and the number of kept patches.
    """
    opened = binary_opening(cand, structure=EIGHT, border_value=0)
    patches, _ = label(opened, structure=EIGHT)
    sizes = np.bincount(patches.ravel())
    keep = sizes >= min_px
    keep[0] = False  # label 0 = background
    return keep[patches], int(keep.sum())


def valid_pixels(bands):
    """True where all bands of a (bands, H, W) composite have a value."""
    return ~np.isnan(bands).any(axis=0)


def yearly_map(change, valid):
    """uint8 map of the yearly run: 1 change, 0 no change, NODATA where a composite has no valid data."""
    out = change.astype("uint8")
    out[~valid] = NODATA
    return out
