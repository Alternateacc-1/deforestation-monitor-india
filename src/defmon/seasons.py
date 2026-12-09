"""Dry-season keys. `djYYYY` = 1 Dec of YYYY-1 to 31 Jan of YYYY (the Dec-Jan season that ends in YYYY).

The Phase 1 seasons keep their old names t1 / t2 / t3 in configs/aois.yaml and in the published file names
(release composites-v1). ALIASES ties each old name to its dj key.
"""

import re
from pathlib import Path

ALIASES = {"t1": "dj2023", "t2": "dj2025", "t3": "dj2026"}
# expected hashes of the published Phase 1 composites, next to the code (as models/models-v2.sha256)
COMPOSITES_V1 = Path(__file__).resolve().parents[2] / "models" / "composites-v1.sha256"


def year(season: str) -> int:
    """2026 for "dj2026"; anything that is not dj + 4 digits is an error."""
    m = re.fullmatch(r"dj(\d{4})", season)
    if not m:
        raise ValueError(f"{season!r} is not a season key like dj2026")
    return int(m.group(1))


def dates(season: str) -> list[str]:
    """[start, end] as date-only strings, both days included (a STAC search treats the end date as 23:59:59)."""
    y = year(season)
    return [f"{y - 1}-12-01", f"{y}-01-31"]


def key(y: int) -> str:
    """Season key of the Dec-Jan season that ends in year y."""
    return f"dj{y}"


def alias(season: str) -> str | None:
    """Old Phase 1 name of a season (t1 for dj2023), or None."""
    year(season)  # check the format
    for old, new in ALIASES.items():
        if new == season:
            return old
    return None


def composites_v1_name(aoi: str, season: str) -> str | None:
    """File name of the published Phase 1 composite of this AOI and season, or None if there is none."""
    from defmon.predict import read_hash_list

    old = alias(season)
    if old is None:
        return None
    name = f"{aoi}_{old}_composite.tif"
    return name if name in read_hash_list(COMPOSITES_V1) else None
