"""Agreement measures between a change map and Hansen GFC loss on a 10 m grid ("within 30 m" = a 3 px disk)."""

import numpy as np
from scipy.ndimage import binary_dilation, label

PX_HA = 0.01  # one 10 m pixel = 0.01 ha
EIGHT = np.ones((3, 3), bool)  # 8-connected patches, as in make_change_map.py
yy, xx = np.mgrid[-3:4, -3:4]
DISK = yy**2 + xx**2 <= 9  # pixel centres within 30 m of the centre (29 pixels)


def near(mask: np.ndarray) -> np.ndarray:
    """Pixels within 30 m of any mask pixel; outside the grid counts as nothing."""
    return binary_dilation(mask, structure=DISK, border_value=0)


def patch_match(a: np.ndarray, b_near: np.ndarray, min_px: int) -> tuple[int, int, int, int]:
    """8-connected patches of `a` with >= min_px pixels: (patches, their px, patches touching b_near, their px)."""
    patches, _ = label(a, structure=EIGHT)
    sizes = np.bincount(patches.ravel())
    keep = sizes >= min_px
    keep[0] = False  # label 0 = background
    hit = np.zeros_like(keep)
    hit[np.unique(patches[a & b_near])] = True
    hit &= keep
    return int(keep.sum()), int(sizes[keep].sum()), int(hit.sum()), int(sizes[hit].sum())


def hansen_mask(lossyear: np.ndarray, treecover: np.ndarray, years: list[int], tc10: bool) -> np.ndarray:
    """Hansen loss in the given year codes (year - 2000); with tc10 only where treecover2000 >= 10%."""
    loss = np.isin(lossyear, years)
    return loss & (treecover >= 10) if tc10 else loss


def measures(a: np.ndarray, h: np.ndarray) -> tuple[int, int, int, int]:
    """(map px with Hansen loss within 30 m, map px, Hansen px with map change within 30 m, Hansen px)."""
    return int((a & near(h)).sum()), int(a.sum()), int((h & near(a)).sum()), int(h.sum())


def share(k: int, n: int) -> str:
    """'k / n px (k / n ha) = x%', or a dash when there is nothing to count."""
    if n == 0:
        return "0 / 0 px = -"
    return f"{k:,} / {n:,} px ({k * PX_HA:.1f} / {n * PX_HA:.1f} ha) = {100 * k / n:.1f}%"
