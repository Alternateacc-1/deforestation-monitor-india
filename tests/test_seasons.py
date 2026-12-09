"""Season keys and the Phase 1 aliases."""

from pathlib import Path

import pytest
import yaml

from defmon import seasons


def test_dates():
    assert seasons.dates("dj2026") == ["2025-12-01", "2026-01-31"]
    assert seasons.dates("dj2023") == ["2022-12-01", "2023-01-31"]
    assert seasons.year("dj2025") == 2025 and seasons.key(2027) == "dj2027"


@pytest.mark.parametrize("bad", ["t1", "dj26", "dj20261", "DJ2026", "dj2026 "])
def test_bad_keys(bad):
    with pytest.raises(ValueError, match="season key"):
        seasons.dates(bad)


def test_aliases_match_the_config():
    # the old names in aois.yaml must describe the same days as their season keys
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "aois.yaml"))
    for old, new in seasons.ALIASES.items():
        assert cfg["dry_seasons"][old] == seasons.dates(new)
    assert seasons.alias("dj2025") == "t2" and seasons.alias("dj2027") is None


def test_published_phase1_composites():
    assert seasons.composites_v1_name("hasdeo_large", "dj2023") == "hasdeo_large_t1_composite.tif"
    assert seasons.composites_v1_name("hasdeo_large", "dj2025") == "hasdeo_large_t2_composite.tif"
    assert seasons.composites_v1_name("singrauli", "dj2025") == "singrauli_t2_composite.tif"
    assert seasons.composites_v1_name("singrauli", "dj2023") is None  # not published
    assert seasons.composites_v1_name("hasdeo_large", "dj2026") is None
