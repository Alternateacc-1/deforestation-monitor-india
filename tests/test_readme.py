"""README: its numbers come from the docs, its wording keeps the project's rules, and it links the site once."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text(encoding="utf-8")
SITE = "https://alternateacc-1.github.io/deforestation-monitor-india/"
NUMBER = re.compile(r"(?<![\w.-])\d+\.\d+(?![\w.])|\d+(?:\.\d+)?%")  # as in tests/test_site.py


def doc(path):
    return (REPO / path).read_text(encoding="utf-8")


def prose(text):
    """The text a reader sees, without code blocks, link targets and HTML tags."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return re.sub(r"<[^>]+>", " ", text)


def found(number, source):
    return re.search(rf"(?<![\d.]){re.escape(number)}(?![\d])", source) is not None


def test_the_key_findings_take_their_numbers_from_the_results():
    findings = README.split("## Key findings")[1].split("\n## ")[0]
    numbers = NUMBER.findall(prose(findings))
    assert numbers and not [n for n in numbers if not found(n, doc("docs/RESULTS.md"))]


def test_every_number_in_the_readme_is_in_the_docs():
    sources = " ".join(
        doc(p) for p in ["docs/RESULTS.md", "MODEL_CARD.md", "docs/PREREGISTRATION.md", "docs/REPRODUCE.md"]
    )
    assert not [n for n in NUMBER.findall(prose(README)) if not found(n, sources)]


def test_the_two_change_map_accuracies_appear_together_with_the_in_sample_note():
    findings = README.split("## Key findings")[1].split("\n## ")[0]
    assert "53.8%" in findings and "93.5%" in findings and "in-sample" in findings
    assert "93.5%" not in README.split("## Key findings")[0]


def test_no_banned_word_outside_code_names_and_quoted_rules():
    text = prose(README).lower().replace('"not validated"', "")
    banned = ["deployed", "validated", "ground truth", "real-time", "monitoring system", "outperforms ndvi", "soon"]
    assert not [w for w in banned if w in text]


def test_the_site_is_linked_once_under_the_headline():
    assert README.count("github.io") == 1
    head = README.split("\n\n")[2:4]
    assert head[0].startswith("**A forest map that looked almost perfect")
    assert f"]({SITE})" in head[1]


def test_the_pictures_are_in_the_repository():
    for name in re.findall(r"(docs/img/[\w.]+)", README):
        assert (REPO / name).is_file(), name
