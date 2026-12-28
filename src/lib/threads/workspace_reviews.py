"""Every review of a workspace and what became of its findings, by their ids (contracts workspace-reviews, finding-answers).

- Owns the table `workspace_reviews`: one round per started review, numbered per workspace. The factory keeps only the latest
  review, so a round is recorded as it starts and ends (`lib.threads.thread_workspaces`, `lib.threads.workspace_follow_ups`)
- A round's findings are all that are open after it: the new ones and those the reviewer kept open, with their old ids
- The agent answers each finding of the latest judged round (its tool `report_fixes`, `record_fix`): fixed, rejected or left
  open. Older rounds hold answers by the finding's position
- `findings_to_settle` gives the next review these findings with their answers, and all the user ever waived
- A rejection the reviewer did not accept is the user's to decide, once per finding: until the agent reported the ruling,
  `findings_to_settle` refuses
- A review that failed judged nothing: its round keeps the reason, without a verdict and findings
- A round's findings are stored as objects; those of older rounds are lines, read by `WorkspaceFinding.of_line`
- `shown_rounds` answers them for the UI. It never waits for a translation: the first call for a round without one has it
  written (`lib.threads.review_translations`), a later one carries it
  - It is stored with the round. Without an answer that fits a call after `RETRY_SECONDS` asks again
  - Older rounds hold a `digest` instead, whose short versions are keyed by the finding's number
- A workspace reviewed before rounds were recorded shows the factory's latest review as its only round. Its translation lives
  in memory only, as there is no row to store it in

What is not `async` here blocks on the database: the event loop calls it through `asyncio.to_thread`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Literal

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from lib.factory_client.factory_workspaces import WorkspaceFinding, is_rejecting
from lib.factory_client.generated_models import (
    FindingAnswer,
    FindingRuling,
    FindingToSettle,
    FindingTranslation,
    Ruling,
    TranslatedFinding,
)
from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.threads import review_translations
from lib.threads.review_translations import StoredTranslation

if TYPE_CHECKING:
    from pathlib import Path

    from psycopg_pool import ConnectionPool

    from lib.factory_client.factory_workspaces import WorkspaceReview

log = logging.getLogger(__name__)

RETRY_SECONDS = 300.0


class NoReviewToAnswer(Exception):
    """The workspace has no ended review with findings, or not the ones the agent names."""


class DisputeUndecided(Exception):
    """The user has not decided yet on rejections the reviewer did not accept; the message names their findings."""

    def __init__(self, finding_ids: list[str]) -> None:
        super().__init__(
            f"The reviewer did not accept that you rejected {', '.join(finding_ids)}, so the user decides. Ask them, report the "
            "decision with `report_fixes` in `user_rulings`, then ask for the review again."
        )


class ReviewFinding(WorkspaceFinding):
    """One finding and what became of it.

    - `problem` and `implications`: it in short, None and empty until the cheap model wrote them
    - `answer`: the agent's with its reason as `note`, None until it answered
    - `kept_open_because`: the reviewer's reason for one carried over from an earlier round, None for a new one
    - `is_disputed`: it waits for the user's decision, which is `ruling` then
    """

    problem: str | None
    implications: list[str]
    answer: Literal["fixed", "rejected", "left_open"] | None
    note: str | None
    kept_open_because: str | None
    is_disputed: bool
    ruling: Ruling | None


class FixReport(BaseModel):
    """The agent's answers to all findings of a round, and what the user decided on any of them."""

    summary: str
    findings: list[FindingAnswer]
    user_rulings: list[FindingRuling] = []


class ReviewFix(BaseModel):
    """What the agent made of a round's findings as a whole; its answers stand with the findings."""

    summary: str


class ReviewRound(BaseModel):
    """One review with the fix that followed it.

    - `state`: `failed` when the review judged nothing; `failure` says why, None when it broke off without a reason
    - `summary`: the review in one sentence; `is_summarizing` while the cheap model writes it
    - `fix`: None until the agent reported it, for good when it never does
    - Times are None for a review of before rounds were recorded
    """

    number: int
    state: Literal["running", "done", "failed"]
    verdict: Literal["approve", "changes"] | None
    started_at: str | None
    ended_at: str | None
    failure: str | None = None
    summary: str | None = None
    is_summarizing: bool = False
    findings: list[ReviewFinding]
    fix: ReviewFix | None = None
    fixed_at: str | None = None


_translating: dict[tuple[str, int], asyncio.Task[None]] = {}
_failed_at: dict[tuple[str, int], float] = {}  # monotonic
_UNRECORDED = 0  # the number in these keys of a review that has no row
# By workspace, with the findings it is of
_unrecorded_translations: dict[str, tuple[list[WorkspaceFinding], StoredTranslation]] = {}


def record_start(pool: ConnectionPool, workspace_id: str, thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO workspace_reviews (workspace_id, thread_id, number)"
            " SELECT %s, %s, coalesce(max(number), 0) + 1 FROM workspace_reviews WHERE workspace_id = %s",
            (workspace_id, thread_id, workspace_id),
        )


def ensure_started(pool: ConnectionPool, workspace_id: str, thread_id: str) -> None:
    """Record the running review as a round unless its start is recorded: its worker may have died in between."""
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO workspace_reviews (workspace_id, thread_id, number)"
            " SELECT %(workspace)s, %(thread)s, coalesce(max(number), 0) + 1 FROM workspace_reviews WHERE workspace_id = %(workspace)s"
            " HAVING NOT coalesce((array_agg(ended_at IS NULL ORDER BY number DESC))[1], false)"
            " ON CONFLICT DO NOTHING",
            {"workspace": workspace_id, "thread": thread_id},
        )


def record_end(pool: ConnectionPool, workspace_id: str, review: WorkspaceReview | None) -> None:
    """The latest round ended with *review*, None when it broke off; nothing when its end is recorded already."""
    verdict, findings, failure = (None, [], None) if review is None else (review.verdict, review.findings, review.failure)
    stored_findings = Jsonb([finding.model_dump(mode="json") for finding in findings])
    reviewed_tree = None if review is None else review.reviewed_tree
    earlier = [] if review is None else [each.model_dump(mode="json") for each in review.earlier]
    with pool.connection() as connection:
        connection.execute(
            "UPDATE workspace_reviews SET ended_at = now(), verdict = %s, findings = %s, failure = %s, reviewed_tree = %s,"
            " earlier = %s"
            " WHERE workspace_id = %s AND ended_at IS NULL"
            " AND number = (SELECT max(number) FROM workspace_reviews WHERE workspace_id = %s)",
            (verdict, stored_findings, failure, reviewed_tree, Jsonb(earlier), workspace_id, workspace_id),
        )


def record_fix(pool: ConnectionPool, workspace_id: str, report: FixReport) -> None:
    """Store the agent's answers to the latest judged round and the user's rulings on it.

    A second report replaces the answers; an earlier ruling stays unless it rules on the same finding.
    """
    with pool.connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
        row = cursor.execute(
            "SELECT * FROM workspace_reviews"
            " WHERE workspace_id = %s AND verdict IS NOT NULL ORDER BY number DESC LIMIT 1 FOR UPDATE",
            (workspace_id,),
        ).fetchone()
        finding_ids = [] if row is None else [finding.id for finding in _stored_findings(row)]
        if row is None or not finding_ids:
            raise NoReviewToAnswer("No review with findings has ended in this workspace: there is nothing to report.")
        _require_known_findings(report, finding_ids)
        fix = report.model_dump(mode="json", include={"summary", "findings"})
        new_rulings = [ruling.model_dump(mode="json") for ruling in report.user_rulings]
        ruling_by_finding = {ruling["finding"]: ruling for ruling in [*(row["rulings"] or []), *new_rulings]}
        rulings = Jsonb(list(ruling_by_finding.values())) if ruling_by_finding else None
        cursor.execute(
            "UPDATE workspace_reviews SET fix = %s, rulings = %s, fixed_at = now() WHERE workspace_id = %s AND number = %s",
            (Jsonb(fix), rulings, workspace_id, row["number"]),
        )


def _require_known_findings(report: FixReport, finding_ids: list[str]) -> None:
    """`NoReviewToAnswer` unless *report* answers each of *finding_ids* once and rules on them at most once."""
    known = ", ".join(finding_ids)
    if sorted(answer.finding for answer in report.findings) != sorted(finding_ids):
        raise NoReviewToAnswer(f"Answer each of the review's findings once, by its id: {known}.")
    ruled_ids = [ruling.finding for ruling in report.user_rulings]
    is_each_named_once = len(set(ruled_ids)) == len(ruled_ids)
    if not is_each_named_once or not set(ruled_ids) <= set(finding_ids):
        raise NoReviewToAnswer(f"`user_rulings` names a finding of the review at most once, by its id: {known}.")


def findings_to_settle(pool: ConnectionPool, workspace_id: str) -> list[FindingToSettle]:
    """What the workspace's next review is told: the latest judged round's findings, and every one the user waived.

    `DisputeUndecided` while the user has to decide on one.
    """
    rows = _rows(pool, workspace_id)
    if undecided_ids := _disputed_ids(rows):
        raise DisputeUndecided(undecided_ids)
    rulings = _rulings(rows)
    waived_ids = {finding_id for finding_id, ruling in rulings.items() if not ruling.must_fix}
    judged_rows = _judged(rows)
    to_settle: dict[str, FindingToSettle] = {}
    for row in judged_rows:
        answers = _answers(row)
        is_latest = row is judged_rows[-1]
        for finding in _stored_findings(row):
            if not is_latest and finding.id not in waived_ids:
                continue
            answer = answers.get(finding.id)
            to_settle[finding.id] = FindingToSettle(
                finding=finding,
                answer=None if answer is None else answer.answer,
                reason=None if answer is None else answer.reason,
                ruling=rulings.get(finding.id),
            )
    return list(to_settle.values())


def disputed_ids(pool: ConnectionPool, workspace_id: str) -> list[str]:
    """The findings of the latest judged round the user has to decide on."""
    return _disputed_ids(_rows(pool, workspace_id))


async def shown_rounds(
    pool: ConnectionPool, workspace_id: str, repository: Path, latest: WorkspaceReview | None
) -> list[ReviewRound]:
    """The workspace's rounds, the oldest first; *latest* is the factory's, for a workspace without recorded ones.

    *repository* holds the reviewed code a translation is made with.
    """
    rows = await asyncio.to_thread(_rows, pool, workspace_id)
    if not rows:
        return [] if latest is None else [_unrecorded_round(pool, workspace_id, repository, latest)]
    return [_shown_round(pool, rows[:count], repository, is_last=count == len(rows)) for count in range(1, len(rows) + 1)]


def _rows(pool: ConnectionPool, workspace_id: str) -> list[dict]:
    with pool.connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
        return cursor.execute("SELECT * FROM workspace_reviews WHERE workspace_id = %s ORDER BY number", (workspace_id,)).fetchall()


def _shown_round(pool: ConnectionPool, rows: list[dict], repository: Path, *, is_last: bool) -> ReviewRound:
    """The round of the last of *rows*, the others are those before it."""
    row = rows[-1]
    findings = _stored_findings(row)
    translation = _stored_translation(row, findings)
    key = (row["workspace_id"], row["number"])
    if translation is None and findings:
        carried_over_ids = frozenset(each["finding"] for each in row["earlier"] or [])
        _translate_once(pool, key, findings, repository, row["reviewed_tree"], carried_over_ids)
    is_running = row["ended_at"] is None and is_last
    return ReviewRound(
        number=row["number"],
        state="done" if row["verdict"] else "running" if is_running else "failed",
        verdict=row["verdict"],
        started_at=row["started_at"].isoformat(),
        ended_at=row["ended_at"] and row["ended_at"].isoformat(),
        failure=row["failure"],
        summary=None if translation is None else translation.summary,
        is_summarizing=key in _translating,
        findings=_shown_findings(findings, translation, rows),
        fix=row["fix"] and ReviewFix.model_validate(row["fix"]),
        fixed_at=row["fixed_at"] and row["fixed_at"].isoformat(),
    )


def _stored_findings(row: dict) -> list[WorkspaceFinding]:
    return [
        WorkspaceFinding.of_line(stored, position, str(row["number"]))
        if isinstance(stored, str)
        else WorkspaceFinding.model_validate(stored)
        for position, stored in enumerate(row["findings"], 1)
    ]


def _judged(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["verdict"]]


def _answers(row: dict) -> dict[str, FindingAnswer]:
    """The agent's answers to the round's findings by their ids; empty until it reported."""
    fix = row["fix"]
    if not fix:
        return {}
    if "outcomes" in fix:  # an older round, answered by the finding's number from 1
        finding_ids = [finding.id for finding in _stored_findings(row)]
        answers = [
            FindingAnswer(
                finding=finding_ids[outcome["finding"] - 1],
                answer="fixed" if outcome["is_fixed"] else "rejected",
                reason=outcome["note"],
            )
            for outcome in fix["outcomes"]
        ]
    else:
        answers = [FindingAnswer.model_validate(answer) for answer in fix["findings"]]
    return {answer.finding: answer for answer in answers}


def _reasons_kept_open(row: dict) -> dict[str, str]:
    """Why the round's reviewer did not settle an earlier finding, by its id."""
    return {each["finding"]: each["reason"] for each in row["earlier"] or [] if not each["is_settled"]}


def _rulings(rows: list[dict]) -> dict[str, Ruling]:
    """The user's latest decision on each finding ruled on in *rows*, by its id."""
    return {ruling["finding"]: Ruling.model_validate(ruling) for row in rows for ruling in row["rulings"] or []}


def _disputed_ids(rows: list[dict]) -> list[str]:
    """The rejecting findings of the latest judged round whose rejection was not accepted and nobody ruled on."""
    judged_rows = _judged(rows)
    if len(judged_rows) < 2:
        return []
    answered_row, latest_row = judged_rows[-2:]
    answers = _answers(answered_row)
    rejected_ids = {finding_id for finding_id, answer in answers.items() if answer.answer == "rejected"}
    unaccepted_ids = rejected_ids & _reasons_kept_open(latest_row).keys()
    undecided_ids = unaccepted_ids - _rulings(rows).keys()
    findings = _stored_findings(latest_row)
    return [finding.id for finding in findings if finding.id in undecided_ids and is_rejecting(finding.severity)]


def _stored_translation(row: dict, findings: list[WorkspaceFinding]) -> FindingTranslation | None:
    """The round's translation or its older digest; None also for a digest with titles only, which is translated anew."""
    if row["translation"]:
        return review_translations.read_translation(row["translation"]["answer"], findings)
    if row["digest"] and "findings" in row["digest"]:
        return _translation_of_digest(row["digest"], findings)
    return None


def _translation_of_digest(digest: dict, findings: list[WorkspaceFinding]) -> FindingTranslation:
    """An older *digest*, `{summary, findings: {<number from 1>: {problem, implications}}}`, tied to the findings' ids."""
    short_versions = digest["findings"]
    translations = [
        TranslatedFinding.model_validate({"finding": finding.id} | short_versions[str(number)])
        for number, finding in enumerate(findings, 1)
        if str(number) in short_versions
    ]
    return FindingTranslation(summary=digest["summary"], translations=translations)


def _unrecorded_round(pool: ConnectionPool, workspace_id: str, repository: Path, review: WorkspaceReview) -> ReviewRound:
    translated_findings, stored = _unrecorded_translations.get(workspace_id, ([], None))
    translation = None
    if stored is not None and translated_findings == review.findings:
        translation = review_translations.read_translation(stored.answer, review.findings)
    key = (workspace_id, _UNRECORDED)
    if translation is None and review.verdict and review.findings:
        _translate_once(pool, key, review.findings, repository, review.reviewed_tree)
    return ReviewRound(
        number=1,
        state="done" if review.verdict else "running" if review.state == "running" else "failed",
        verdict=review.verdict,
        started_at=None,
        ended_at=None,
        failure=review.failure,
        summary=None if translation is None else translation.summary,
        is_summarizing=key in _translating,
        findings=_shown_findings(review.findings, translation, []),
    )


def _shown_findings(
    findings: list[WorkspaceFinding], translation: FindingTranslation | None, rows: list[dict]
) -> list[ReviewFinding]:
    """The *findings* in the reviewer's order, translated as far as *translation* names them.

    What became of them is read from *rows*, their round's last; without any nothing is known of it.
    """
    translations = [] if translation is None else translation.translations
    translated_by_id = {translated.finding: translated for translated in translations}
    answers = _answers(rows[-1]) if rows else {}
    reasons_kept_open = _reasons_kept_open(rows[-1]) if rows else {}
    rulings = _rulings(rows)
    disputed = _disputed_ids(rows)
    shown_findings = []
    for finding in findings:
        translated = translated_by_id.get(finding.id)
        answer = answers.get(finding.id)
        shown = ReviewFinding(
            **finding.model_dump(),
            problem=None if translated is None else translated.problem,
            implications=[] if translated is None else translated.implications,
            answer=None if answer is None else answer.answer,
            note=None if answer is None else answer.reason,
            kept_open_because=reasons_kept_open.get(finding.id),
            is_disputed=finding.id in disputed,
            ruling=rulings.get(finding.id),
        )
        shown_findings.append(shown)
    return shown_findings


def _translate_once(
    pool: ConnectionPool,
    key: tuple[str, int],
    findings: list[WorkspaceFinding],
    repository: Path,
    reviewed_tree: str | None,
    carried_over_ids: frozenset[str] = frozenset(),
) -> None:
    """Start the round's translation unless one is under way or failed within `RETRY_SECONDS`."""
    if key in _translating or time.monotonic() - _failed_at.get(key, -RETRY_SECONDS) < RETRY_SECONDS:
        return
    _translating[key] = asyncio.create_task(_translate(pool, key, findings, repository, reviewed_tree, carried_over_ids))


async def _translate(
    pool: ConnectionPool,
    key: tuple[str, int],
    findings: list[WorkspaceFinding],
    repository: Path,
    reviewed_tree: str | None,
    carried_over_ids: frozenset[str],
) -> None:
    try:
        translation = await review_translations.translate(findings, repository, reviewed_tree, carried_over_ids)
        if key[1] == _UNRECORDED:
            _unrecorded_translations[key[0]] = (findings, translation)
        else:
            await asyncio.to_thread(_store_translation, pool, key, translation)
        _failed_at.pop(key, None)
    except (UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable) as exc:
        log.warning("Review %s of workspace %s is shown without its translation: %s", key[1], key[0], exc)
        _failed_at[key] = time.monotonic()
    finally:
        del _translating[key]


def _store_translation(pool: ConnectionPool, key: tuple[str, int], translation: StoredTranslation) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE workspace_reviews SET translation = %s WHERE workspace_id = %s AND number = %s",
            (Jsonb(translation.model_dump(mode="json")), *key),
        )
