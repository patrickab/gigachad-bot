"""`lib.threads.workspace_reviews`: what the cheap model's answer and the reviewer's findings are read as."""

import pytest

from lib.factory_client.factory_workspaces import WorkspaceReview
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


def test_the_short_version_is_read_with_sentences_and_bullets():
    digest = workspace_reviews._read_digest(
        "**Summary:** Two bugs.\n\n1.\nProblem: The lock leaks.\nImplication: Merges hang.\n\n"
        "2. **Problem:** The list is stale.\nImplication:\n- 3 sessions are missing\n- Counts are wrong\n",
        2,
    )
    assert digest is not None
    assert digest.model_dump() == {
        "summary": "Two bugs.",
        "findings": {
            1: {"problem": "The lock leaks.", "implications": ["Merges hang."]},
            2: {"problem": "The list is stale.", "implications": ["3 sessions are missing", "Counts are wrong"]},
        },
    }


@pytest.mark.parametrize(
    "answer",
    [
        "Summary: Only a summary",
        "1.\nProblem: No summary",
        "I cannot help with that",
        "Summary: s\n### Finding 1\nProblem: A\n### Finding 2\nProblem: B",
        "Summary: s\n3.\nProblem: Of no finding",
    ],
)
def test_an_answer_in_another_form_is_no_short_version(answer):
    assert workspace_reviews._read_digest(answer, 2) is None


@pytest.mark.parametrize(
    ("answer", "problem", "implications"),
    [
        ("1.\n- Problem: A\n- Implication: B", "A", ["B"]),
        ("**1. Problem:** A\n**Implication**: B", "A", ["B"]),
        ("1.\nProblem: A\nImplications:\n1. B\n2. C", "A", ["B", "C"]),
        ("1.\nProblem: `src/**/*.ts` is skipped", "`src/**/*.ts` is skipped", []),
    ],
)
def test_the_short_version_is_read_in_forms_close_to_the_asked_one(answer, problem, implications):
    digest = workspace_reviews._read_digest(f"Summary: s\n{answer}", 2)
    assert digest is not None
    assert digest.model_dump()["findings"] == {1: {"problem": problem, "implications": implications}}


def test_an_unrecorded_short_version_is_ignored_once_the_findings_changed(monkeypatch):
    digest = workspace_reviews._read_digest("Summary: Old\n1.\nProblem: Old problem", 1)
    monkeypatch.setattr(workspace_reviews, "_unrecorded_digests", {"w": (["a.py:1 minor: Old"], digest)})
    asked = []
    monkeypatch.setattr(workspace_reviews, "_write_digest_once", lambda pool, key, findings: asked.append(findings))

    def shown(finding: str):
        review = WorkspaceReview(state="done", verdict="changes", findings=[finding], has_brief=True)
        return workspace_reviews._unrecorded_round(None, "w", review).summary  # ty: ignore[invalid-argument-type]

    assert (shown("a.py:1 minor: Old"), asked) == ("Old", [])
    assert (shown("a.py:1 minor: New"), asked) == (None, [["a.py:1 minor: New"]])


def test_a_stored_short_version_of_the_former_shape_is_written_anew():
    assert workspace_reviews._stored_digest({"digest": {"summary": "Old", "titles": {"1": "Old title"}}}) is None
