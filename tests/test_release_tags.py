"""Release tags: built in one place from the short region slug in configs/aois.yaml."""

import json

import pytest

from defmon import annual


def test_yearly_tags_and_reruns():
    assert annual.release_tag("hasdeo_large", 2026) == "audit-2026-hasdeo"
    assert annual.release_tag("hasdeo_large", 2026, run=2) == "audit-2026-hasdeo-r2"
    assert annual.release_tag("singrauli", 2027, run=3) == "audit-2027-singrauli-r3"
    with pytest.raises(ValueError, match="run must be 1 or more"):
        annual.release_tag("hasdeo_large", 2026, run=0)


def test_pilot_tag():
    assert annual.pilot_tag("hasdeo_large", 2026, "48326505255") == "pilot-2026-hasdeo-48326505255"
    with pytest.raises(ValueError, match="GitHub run id"):
        annual.pilot_tag("hasdeo_large", 2026, "latest")


def test_no_tag_without_a_slug():
    with pytest.raises(ValueError, match="hasdeo has no slug"):  # the 10 km box is never a yearly region
        annual.release_tag("hasdeo", 2026)
    with pytest.raises(ValueError, match="not the AOI name"):
        annual.pilot_tag("hasdeo", 2026, "1")
    with pytest.raises(ValueError, match="nowhere is not an AOI"):
        annual.release_tag("nowhere", 2026)


@pytest.mark.parametrize(
    "aois, match",
    [
        ({"a": {"slug": "x"}, "b": {"slug": "x"}}, "same slug"),
        ({"a": {"slug": "Has-deo"}}, "no slug of lowercase letters"),
    ],
)
def test_bad_slugs_are_refused(tmp_path, monkeypatch, aois, match):
    config = tmp_path / "aois.yaml"
    config.write_text(json.dumps({"aois": aois}))  # JSON is also YAML
    monkeypatch.setattr(annual, "AOIS_CONFIG", config)
    with pytest.raises(ValueError, match=match):
        annual.release_tag("a", 2026)
