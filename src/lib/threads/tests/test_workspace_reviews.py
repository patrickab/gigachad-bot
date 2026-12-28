"""`lib.threads.workspace_reviews`: what the cheap model's answer and the reviewer's findings are read as."""

from datetime import UTC, datetime

import pytest

from lib.factory_client.factory_workspaces import WorkspaceFinding, WorkspaceReview
from lib.factory_client.generated_models import WorkspaceReviewDone
from lib.threads import workspace_reviews


@pytest.mark.parametrize(
    ("finding", "expected"),
    [
        ("src/a.tsx:12 medium: Typo in `b`", ("medium", "src/a.tsx", 12, "Typo in `b`")),
        ("src/a.py high: No line\nand two", ("high", "src/a.py", None, "No line\nand two")),
        ("Something is off", ("medium", "", None, "Something is off")),
        ("src/a.py:1 note: No severity", ("medium", "", None, "src/a.py:1 note: No severity")),
        ("src/a.py:1 blocker: Crash", ("critical", "src/a.py", 1, "Crash")),
        ("src/a.py:1 major: Bug", ("high", "src/a.py", 1, "Bug")),
        ("src/a.py:1 minor: Typo", ("medium", "src/a.py", 1, "Typo")),
    ],
)
def test_a_finding_is_split_into_place_severity_and_text(finding, expected):
    parsed = WorkspaceFinding.of_line(finding, 1, "1")
    assert (parsed.severity, parsed.file, parsed.line, parsed.claim) == expected
    assert (parsed.failing_scenario, parsed.fix) == (None, None)


def test_the_text_of_a_finding_read_from_a_line_names_todays_severity():
    lines = ["src/a.py:1 high: Bug", "src/a.py:1 major: Bug", "Something is off"]
    texts = [WorkspaceFinding.of_line(line, 1, "1").text for line in lines]
    assert texts == ["src/a.py:1 high: Bug", "src/a.py:1 high: Bug", "Something is off"]


def _stored_round(number: int, findings: list) -> workspace_reviews.ReviewRound:
    now = datetime.now(UTC)
    row = {"workspace_id": "w", "number": number, "verdict": "changes", "started_at": now, "ended_at": now, "failure": None}
    row |= {"findings": findings, "digest": {"summary": "s", "findings": {}}, "fix": None, "fixed_at": None}
    return workspace_reviews._shown_round(None, row, is_last=True)  # ty: ignore[invalid-argument-type]


def test_the_lines_of_a_stored_round_get_ids_that_stay_and_differ_between_places_and_rounds():
    lines = ["a.py:1 medium: x", "a.py:1 medium: x"]
    first, again, second = (
        [finding.id for finding in _stored_round(number, lines).findings] for number in (1, 1, 2)
    )
    assert first == again
    assert len({*first, *second}) == 4


def test_the_lines_of_an_older_factory_are_stored_with_the_ids_they_were_read_with():
    done = WorkspaceReviewDone(state="done", verdict="changes", findings=["a.py:1 high: x", "off"], brief="b")
    read, again = WorkspaceReview.of(done), WorkspaceReview.of(done)
    shown = _stored_round(1, [finding.model_dump(mode="json") for finding in read.findings]).findings
    assert [finding.id for finding in shown] == [finding.id for finding in again.findings]
    assert [(finding.file, finding.claim) for finding in shown] == [("a.py", "x"), ("", "off")]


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
    monkeypatch.setattr(workspace_reviews, "_unrecorded_digests", {"w": (["a.py:1 medium: Old"], digest)})
    asked = []
    monkeypatch.setattr(workspace_reviews, "_write_digest_once", lambda pool, key, findings: asked.extend(findings))

    def shown(finding: str):
        review = WorkspaceReview(state="done", verdict="changes", findings=[WorkspaceFinding.of_line(finding, 1, "")], has_brief=True)
        return workspace_reviews._unrecorded_round(None, "w", review).summary  # ty: ignore[invalid-argument-type]

    assert (shown("a.py:1 medium: Old"), asked) == ("Old", [])
    assert (shown("a.py:1 medium: New"), [finding.text for finding in asked]) == (None, ["a.py:1 medium: New"])


def test_a_stored_short_version_of_the_former_shape_is_written_anew():
    assert workspace_reviews._stored_digest({"digest": {"summary": "Old", "titles": {"1": "Old title"}}}) is None
