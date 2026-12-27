"""`lib.threads.workspace_reviews`: what the cheap model's answer and the reviewer's findings are read as."""

import pytest

from lib.threads import workspace_reviews


@pytest.mark.parametrize(
    ("finding", "expected"),
    [
        ("src/a.tsx:12 minor: Typo in `b`", ("minor", "src/a.tsx:12", "Typo in `b`")),
        ("src/a.py major: No line\nand two", ("major", "src/a.py", "No line\nand two")),
        ("Something is off", (None, None, "Something is off")),
    ],
)
def test_a_finding_is_split_into_place_severity_and_text(finding, expected):
    parsed = workspace_reviews._parsed(finding, None)
    assert (parsed.severity, parsed.place, parsed.text) == expected


def test_the_first_plain_line_is_the_summary_and_numbered_lines_are_titles():
    digest = workspace_reviews._read_digest("2 real bugs, the rest is small.\n\n1: The lock leaks\n2. A typo\n")
    assert digest is not None
    assert (digest.summary, digest.titles) == ("2 real bugs, the rest is small.", {1: "The lock leaks", 2: "A typo"})
    assert workspace_reviews._read_digest("1: only a title") is None
