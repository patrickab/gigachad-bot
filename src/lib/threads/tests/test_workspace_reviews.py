"""`lib.threads.workspace_reviews`: what the cheap model's answer and the reviewer's findings are read as."""

from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any

import pytest

from lib.factory_client.factory_workspaces import SEVERITIES, WorkspaceFinding, WorkspaceReview
from lib.factory_client.generated_models import WorkspaceReviewDone
from lib.threads import workspace_reviews
from lib.threads.review_translations import StoredTranslation

REPOSITORY = Path("/repo")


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


def _stored_round(
    number: int, findings: list, digest: dict | None = None, answer: str | None = None, fix: dict | None = None
) -> workspace_reviews.ReviewRound:
    now = datetime.now(UTC)
    row = {"workspace_id": "w", "number": number, "verdict": "changes", "started_at": now, "ended_at": now, "failure": None}
    row |= {"findings": findings, "fix": fix, "fixed_at": None, "reviewed_tree": None, "earlier": None, "rulings": None}
    row |= {"digest": digest or {"summary": "s", "findings": {}}, "translation": answer and {"answer": answer}}
    return workspace_reviews._shown_round(None, [row], REPOSITORY, is_last=True)  # ty: ignore[invalid-argument-type]


@pytest.fixture(name="asked")
def asked_fixture(monkeypatch) -> list[WorkspaceFinding]:
    """The findings a translation was asked for; none is made."""
    asked: list[WorkspaceFinding] = []
    monkeypatch.setattr(workspace_reviews, "_translate_once", lambda pool, key, findings, *place: asked.extend(findings))
    return asked


def _finding(finding_id: str) -> dict[str, Any]:
    place = {"file": "a.py", "line": 1, "severity": SEVERITIES[-1]}
    return {"id": finding_id, "claim": f"claim {finding_id}", "failing_scenario": None, "fix": None} | place


def _answer(*finding_ids: str, summary: str = "Two bugs.") -> str:
    translations = [{"finding": each, "problem": f"problem {each}", "implications": [f"follows {each}"]} for each in finding_ids]
    return json.dumps({"summary": summary, "translations": translations})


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


def _shown_answers(shown: workspace_reviews.ReviewRound) -> list[tuple[str, str | None, str | None]]:
    return [(finding.id, finding.answer, finding.note) for finding in shown.findings]


def test_answers_stored_by_number_are_read_at_that_position():
    outcomes = [{"finding": 2, "is_fixed": True, "note": "Renamed"}, {"finding": 1, "is_fixed": False, "note": "Meant so"}]
    shown = _stored_round(1, [_finding("one"), _finding("two")], fix={"summary": "Done", "outcomes": outcomes})
    assert _shown_answers(shown) == [("one", "rejected", "Meant so"), ("two", "fixed", "Renamed")]
    assert shown.fix == workspace_reviews.ReviewFix(summary="Done")


def test_a_finding_left_open_is_shown_as_left_open():
    answers = [{"finding": "two", "answer": "left_open", "reason": "Needs a migration"}]
    shown = _stored_round(1, [_finding("one"), _finding("two")], fix={"summary": "Done", "findings": answers})
    assert _shown_answers(shown) == [("one", None, None), ("two", "left_open", "Needs a migration")]


def test_a_translation_is_shown_at_the_finding_it_names(asked):
    shown = _stored_round(1, [_finding("one"), _finding("two"), _finding("three")], answer=_answer("unknown", "three", "one"))
    assert shown.summary == "Two bugs."
    assert [(finding.id, finding.problem, finding.implications) for finding in shown.findings] == [
        ("one", "problem one", ["follows one"]),
        ("two", None, []),
        ("three", "problem three", ["follows three"]),
    ]
    assert asked == []


def test_an_older_digest_is_shown_by_position(asked):
    digest = {"summary": "Old", "findings": {"2": {"problem": "The lock leaks.", "implications": ["Merges hang."]}}}
    shown = _stored_round(1, [_finding("one"), _finding("two")], digest)
    assert (shown.summary, asked) == ("Old", [])
    first, second = shown.findings
    assert (first.problem, first.implications) == (None, [])
    assert (second.problem, second.implications) == ("The lock leaks.", ["Merges hang."])


def test_a_digest_with_titles_only_is_translated_anew(asked):
    shown = _stored_round(1, [_finding("one")], {"summary": "Old", "titles": {"1": "Old title"}})
    assert (shown.summary, [finding.id for finding in asked]) == (None, ["one"])


@pytest.mark.parametrize(
    "answer",
    ["I cannot help with that", "[]", '{"summary": "No translations"}', _answer(), _answer("unknown"), _answer("one", summary=" ")],
)
def test_an_answer_that_does_not_fit_counts_as_none(asked, answer):
    shown = _stored_round(1, [_finding("one")], answer=answer)
    assert (shown.summary, shown.findings[0].problem) == (None, None)
    assert [finding.id for finding in asked] == ["one"]


def test_an_unrecorded_translation_is_ignored_once_the_findings_changed(monkeypatch, asked):
    old, new = (WorkspaceFinding.model_validate(_finding(finding_id)) for finding_id in ("old", "new"))
    call = {"request": "r", "contract": "c", "model": "m", "usd": None, "seconds": 1.0, "at": "2026-11-19T10:00:00Z"}
    translation = StoredTranslation.model_validate(call | {"answer": _answer("old", summary="Old")})
    monkeypatch.setattr(workspace_reviews, "_unrecorded_translations", {"w": ([old], translation)})

    def shown_summary(finding: WorkspaceFinding) -> str | None:
        review = WorkspaceReview(state="done", verdict="changes", findings=[finding], has_brief=True)
        return workspace_reviews._unrecorded_round(None, "w", REPOSITORY, review).summary  # ty: ignore[invalid-argument-type]

    assert (shown_summary(old), asked) == ("Old", [])
    assert (shown_summary(new), asked) == (None, [new])
