"""Accuracy statements of the release summary and notes, checked word for word against the pre-registered texts."""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load_release():
    spec = importlib.util.spec_from_file_location("make_release", REPO / "scripts" / "data" / "make_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mr = load_release()

# typed from docs/PREREGISTRATION.md, filled for the pilot pair Dec 2024-Jan 2025 -> Dec 2025-Jan 2026
PILOT_CHANGE = (
    "Phase-1 check (Hasdeo, Dec 2022-Jan 2023 to Dec 2024-Jan 2025, 2-year interval, U-Net out-of-fold 1 ha change"
    " map, 80 stratified points, one labeller): 14 of 26 decided mapped-change points were loss (user's accuracy"
    " 53.8%, 95% CI 34.3-73.4; likely optimistic). Estimated loss 127.3 ha (95% CI 81.1-173.5) against 236.5 ha"
    " mapped. Omission was not measurable. The maps shown use models trained on all Hasdeo labels of Dec 2022-Jan"
    " 2023 and Dec 2024-Jan 2025, and a 1-year interval. Their accuracy has not been measured. Mapped areas are not"
    " loss estimates."
)
PILOT_TRAINING = (
    "Training seasons: before (Dec 2024-Jan 2025) was a training season; after (Dec 2025-Jan 2026) was not."
)
HASDEO_FOREST = (
    "The models were trained on Hasdeo labels of Dec 2022-Jan 2023 and Dec 2024-Jan 2025. No accuracy has been"
    " measured for these season maps; a season that was a training season (see above) is in-sample."
)
SINGRAULI_CHANGE = (
    "Not validated: no accuracy has been measured for any Singrauli change map. Mapped areas are not loss estimates."
)
SINGRAULI_TRAINING = "The models were trained on Hasdeo labels only; no Singrauli imagery was in the training data."
SINGRAULI_FOREST = (
    "Forest = model score above 0.5. Deployed U-Net overall accuracy 86.2% (SE 4.1) on 100 reference points (74"
    " decided), measured on the Phase-1 map of Dec 2024-Jan 2025 only (one labeller, Esri view + Sentinel-2 chips)."
    " Other seasons: not measured."
)


def test_season_labels():
    assert mr.season_label("dj2025") == "Dec 2024-Jan 2025"
    assert mr.season_label("dj2023") == "Dec 2022-Jan 2023"


def test_pilot_pair():
    first, change, forest = mr.statements("hasdeo_large", "dj2025", "dj2026", [], "models-v2")
    assert first == "1-year interval, accuracy not measured."
    assert change == [PILOT_CHANGE, PILOT_TRAINING]
    assert forest == HASDEO_FOREST


def test_two_year_interval_names_the_skipped_year():
    skipped = [{"season": "dj2025", "tag": "audit-2025-hasdeo"}]
    first, change, _ = mr.statements("hasdeo_large", "dj2024", "dj2026", skipped, "models-v2")
    assert first == "2-year interval, accuracy not measured."
    assert "and a 2-year interval." in change[0]
    assert change[1] == (
        "Training seasons: before (Dec 2023-Jan 2024) was not a training season; after (Dec 2025-Jan 2026) was not."
    )
    assert change[2] == (
        "Dec 2024-Jan 2025 had insufficient data (audit-2025-hasdeo), so this map compares Dec 2023-Jan 2024 with"
        " Dec 2025-Jan 2026, a 2-year interval. The Phase-1 2-year result was for out-of-fold maps of another pair;"
        " it does not describe this map."
    )


def test_singrauli():
    assert mr.statements("singrauli", "dj2025", "dj2026", [], "models-v2") == (
        "1-year interval, not validated.",
        [SINGRAULI_CHANGE, SINGRAULI_TRAINING],
        SINGRAULI_FOREST,
    )
    skipped = [{"season": "dj2028", "tag": "audit-2028-singrauli"}, {"season": "dj2027", "tag": "audit-2027-singrauli"}]
    _, change, _ = mr.statements("singrauli", "dj2026", "dj2029", skipped, "models-v2")
    assert change[2].startswith(
        "Dec 2026-Jan 2027 and Dec 2027-Jan 2028 had insufficient data (audit-2027-singrauli, audit-2028-singrauli),"
        " so this map compares Dec 2025-Jan 2026 with Dec 2028-Jan 2029, a 3-year interval."
    )


@pytest.mark.parametrize(
    "aoi, before, after, skipped, release, match",
    [
        ("hasdeo", "dj2025", "dj2026", [], "models-v2", "no accuracy statements .* hasdeo"),
        ("hasdeo_large", "dj2025", "dj2026", [], "models-v3", "no accuracy statements .* models-v3"),
        ("hasdeo_large", "dj2027", "dj2028", [], "models-v2", "wait for the 2027 re-test lines"),
        ("hasdeo_large", "dj2024", "dj2026", [], "models-v2", "seasons between"),
        ("singrauli", "dj2025", "dj2026", [{"season": "dj2024", "tag": "x"}], "models-v2", "seasons between"),
    ],
)
def test_no_statement_no_release(aoi, before, after, skipped, release, match):
    with pytest.raises(SystemExit, match=match):
        mr.statements(aoi, before, after, skipped, release)


def test_frozen_texts_for_later():
    # the wording is fixed (docs/PREREGISTRATION.md); the validation line and the shared layer are filled below
    assert mr.VALIDATION_NOT_DONE == "A planned validation of the Dec 2025-Jan 2026 map was not done: {reason}."
    assert mr.VALIDATION_DONE.startswith("Hasdeo validation of the Dec 2024-Jan 2025 -> Dec 2025-Jan 2026 map")
    assert mr.VALIDATION_DONE.endswith("against {z} ha mapped. Measured for that map only.")
    assert mr.SHARED_LAYER.endswith("Measured for that map only. The 53.8% above does not describe this layer.")


def test_notes_have_no_run_numbers():
    notes = mr.notes_text(False, [PILOT_CHANGE, PILOT_TRAINING, HASDEO_FOREST])
    assert notes.startswith("Detected canopy change with stated uncertainty.\n\n")
    assert mr.NO_PATCHES not in notes and mr.DRY_LINE not in notes
    assert mr.notes_text(True, [mr.INSUFFICIENT]).startswith(f"{mr.DRY_LINE}\n\nDetected canopy change")


def test_commit_from_the_host_when_git_is_missing(monkeypatch):
    def no_git(*args, **kwargs):
        raise OSError("git not found")

    monkeypatch.setattr(mr.subprocess, "run", no_git)
    monkeypatch.delenv("DEFMON_GIT_COMMIT", raising=False)
    assert mr.git_commit() == {"commit": "unknown", "dirty": None}
    monkeypatch.setenv("DEFMON_GIT_COMMIT", "a" * 40)
    monkeypatch.setenv("DEFMON_GIT_DIRTY", "false")
    assert mr.git_commit() == {"commit": "a" * 40, "dirty": False, "source": "host (no git in the container)"}
    monkeypatch.setenv("DEFMON_GIT_DIRTY", "maybe")
    assert mr.git_commit()["commit"] == "unknown"


# the validation line: its numbers come from the scorer's printed output in reference/, never typed here
SCORE = REPO / "reference" / "hasdeo_large_dj2025_dj2026_9b_draw1_score.txt"


def test_the_validation_template_is_the_preregistered_one():
    prereg = " ".join((REPO / "docs" / "PREREGISTRATION.md").read_text(encoding="utf-8").split())
    start = prereg.index('"Hasdeo validation of the Dec 2024-Jan 2025')
    quoted = prereg[start + 1 : prereg.index('"', start + 1)]
    assert quoted == mr.VALIDATION_DONE


def test_the_pinned_hash_is_the_published_one():
    sums = (REPO / "reference" / "SHA256SUMS").read_text().splitlines()
    assert f"{mr.VALIDATION_SCORE_SHA256} *{SCORE.name}" in sums
    assert mr.VALIDATION_SCORE == SCORE


def test_the_validation_line_quotes_the_score_file():
    lines = SCORE.read_bytes().decode("ascii").split("\r\n")
    ua = lines[lines.index("2) User's accuracy of the U-Net change map (1a + 1b)") + 1].strip()
    area = next(line.strip() for line in lines if line.startswith("   estimated loss "))
    # "93.5% (95% CI ...)" and "estimated loss ... ha mapped" as printed, put into the pre-registered sentence
    expected = (
        "Hasdeo validation of the Dec 2024-Jan 2025 -> Dec 2025-Jan 2026 map (models-v2, 1-year interval, 80 stratified"
        f" points, one labeller, blind to the map): user's accuracy {ua}; {area}. Measured for that map only."
    )
    assert mr.validation_line() == expected


@pytest.mark.parametrize("change", ["one byte", "line ends"])
def test_a_changed_score_file_stops(tmp_path, monkeypatch, change):
    data = SCORE.read_bytes()
    data = data.replace(b"93.5%", b"93.6%") if change == "one byte" else data.replace(b"\r\n", b"\n")
    copy = tmp_path / SCORE.name
    copy.write_bytes(data)
    monkeypatch.setattr(mr, "VALIDATION_SCORE", copy)
    with pytest.raises(SystemExit, match="is not the scored file"):
        mr.validation_line()


def test_the_validation_line_follows_the_phase1_check_from_2027():
    assert mr.hasdeo_change(1, "dj2026") == [PILOT_CHANGE]
    change = mr.hasdeo_change(1, "dj2027")
    assert change == [PILOT_CHANGE, mr.validation_line()]


def test_2026_and_singrauli_do_not_read_the_score_file(tmp_path, monkeypatch):
    monkeypatch.setattr(mr, "VALIDATION_SCORE", tmp_path / "missing.txt")
    assert mr.statements("hasdeo_large", "dj2025", "dj2026", [], "models-v2")[1] == [PILOT_CHANGE, PILOT_TRAINING]
    assert mr.statements("singrauli", "dj2025", "dj2026", [], "models-v2")[1][0] == SINGRAULI_CHANGE


# the shared-layer statement: its numbers come from the same score file, never typed here
def test_the_shared_template_is_the_preregistered_one():
    prereg = " ".join((REPO / "docs" / "PREREGISTRATION.md").read_text(encoding="utf-8").split())
    start = prereg.index('"Shown because a test pre-registered on 2026-12-10')
    quoted = prereg[start + 1 : prereg.index('"', start + 1)]
    assert quoted == mr.SHARED_LAYER


def test_the_shared_line_quotes_the_score_file():
    lines = SCORE.read_bytes().decode("ascii").split("\r\n")
    assert "   verdict: supported" in lines
    both = next(line.strip() for line in lines if line.startswith("   1a: "))
    unet_only = next(line.strip() for line in lines if line.startswith("   1b: "))
    fisher = next(line.strip() for line in lines if line.startswith("   difference in loss share "))
    # "1a: 19 of 19 decided points loss (100.0%, 95% Wilson 83.2-100.0); undecided 1" as printed, split by hand
    k, n = both.split(": ")[1].split(" decided")[0].split(" of ")
    x, wilson = both.split("(")[1].split(")")[0].split("%, 95% Wilson ")
    a, b = wilson.split("-")
    k2, n2 = unet_only.split(": ")[1].split(" decided")[0].split(" of ")
    p = fisher.split("Fisher one-sided p = ")[1]
    expected = (
        "Shown because a test pre-registered on 2026-12-10 supported it: on the Hasdeo Dec 2024-Jan 2025 -> Dec"
        f" 2025-Jan 2026 map of models-v2 (one labeller), {k} of {n} decided points where both models map change were"
        f" loss ({x}%, 95% Wilson {a}-{b}), against {k2} of {n2} where only the U-Net does (Fisher one-sided p = {p})."
        " Measured for that map only. The 53.8% above does not describe this layer."
    )
    assert mr.shared_line() == expected
    assert "{" not in expected and "}" not in expected
    assert (k, n, x, a, b, k2, n2, p) == ("19", "19", "100.0", "83.2", "100.0", "7", "10", "0.0328")


@pytest.mark.parametrize(
    "old, new, match",
    [
        (b"   verdict: supported", b"   verdict: does not support", "does not say"),
        (b"   1b: 7 of 10", b"   1a: 7 of 10", "exactly one line"),  # two 1a lines, no 1b line
        (b"Fisher one-sided p = 0.0328", b"Fisher one-sided p = n/a", "exactly one line"),
    ],
)
def test_the_shared_line_needs_its_lines(tmp_path, monkeypatch, old, new, match):
    data = SCORE.read_bytes()
    assert data.count(old) == 1
    copy = tmp_path / SCORE.name
    copy.write_bytes(data.replace(old, new))
    monkeypatch.setattr(mr, "VALIDATION_SCORE", copy)
    monkeypatch.setattr(mr, "VALIDATION_SCORE_SHA256", mr.hashlib.sha256(copy.read_bytes()).hexdigest())
    with pytest.raises(SystemExit, match=match):
        mr.shared_line()


def test_the_shared_line_checks_the_pin(tmp_path, monkeypatch):
    copy = tmp_path / SCORE.name
    copy.write_bytes(SCORE.read_bytes().replace(b"p = 0.0328", b"p = 0.0329"))
    monkeypatch.setattr(mr, "VALIDATION_SCORE", copy)
    with pytest.raises(SystemExit, match="is not the scored file"):
        mr.shared_line()


def test_2027_has_statements_and_2028_waits():
    first, change, forest = mr.statements("hasdeo_large", "dj2026", "dj2027", [], "models-v2")
    assert change[:2] == mr.hasdeo_change(1, "dj2027") and len(change) == 3
    assert change[2] == (
        "Training seasons: before (Dec 2025-Jan 2026) was not a training season; after (Dec 2026-Jan 2027) was not."
    )
    assert first == "1-year interval, accuracy not measured." and forest == HASDEO_FOREST


def test_a_2028_hasdeo_release_stops_before_the_gate(tmp_path, monkeypatch):
    # an empty work folder: the stop comes before gate.json is read, so an INSUFFICIENT_DATA run stops too
    monkeypatch.setenv("WORK_DIR", str(tmp_path))
    with pytest.raises(SystemExit, match="wait for the 2027 re-test lines"):
        mr.main("hasdeo_large", "dj2027", "dj2028")
