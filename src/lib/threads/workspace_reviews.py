"""Every review of a workspace and what its agent made of the findings (contract workspace-reviews).

- Owns the table `workspace_reviews`: one round per started review, numbered per workspace. The factory keeps only the latest
  review, so a round is recorded as it starts and ends (`lib.threads.thread_workspaces`, `lib.threads.workspace_follow_ups`)
- The agent reports per finding whether it fixed or rejected it (its tool `report_fixes`, `record_fix`). Findings are numbered
  from 1 in the order the reviewer gave them, which is how the agent is told them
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

from lib.factory_client.factory_workspaces import WorkspaceFinding
from lib.factory_client.generated_models import FindingTranslation, TranslatedFinding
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


class ReviewFinding(WorkspaceFinding):
    """One finding; `problem` and `implications` are it in short, None and empty until the cheap model wrote them."""

    problem: str | None
    implications: list[str]


class FindingOutcome(BaseModel):
    """What the agent did about the finding of this number: fixed it, or rejected it, and how or why in a few words."""

    finding: int
    is_fixed: bool
    note: str


class ReviewFix(BaseModel):
    summary: str
    outcomes: list[FindingOutcome]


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
    with pool.connection() as connection:
        connection.execute(
            "UPDATE workspace_reviews SET ended_at = now(), verdict = %s, findings = %s, failure = %s, reviewed_tree = %s"
            " WHERE workspace_id = %s AND ended_at IS NULL"
            " AND number = (SELECT max(number) FROM workspace_reviews WHERE workspace_id = %s)",
            (verdict, stored_findings, failure, reviewed_tree, workspace_id, workspace_id),
        )


def record_fix(pool: ConnectionPool, workspace_id: str, fix: ReviewFix) -> None:
    """Store what the agent made of the latest round's findings; a second report replaces the first."""
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT number, jsonb_array_length(findings) FROM workspace_reviews"
            " WHERE workspace_id = %s AND verdict IS NOT NULL ORDER BY number DESC LIMIT 1",
            (workspace_id,),
        ).fetchone()
        if row is None or row[1] == 0:
            raise NoReviewToAnswer("No review with findings has ended in this workspace: there is nothing to report.")
        number, count = row
        if sorted(outcome.finding for outcome in fix.outcomes) != list(range(1, count + 1)):
            raise NoReviewToAnswer(f"Name each of the review's findings once, by its number from 1 to {count}.")
        connection.execute(
            "UPDATE workspace_reviews SET fix = %s, fixed_at = now() WHERE workspace_id = %s AND number = %s",
            (Jsonb(fix.model_dump(mode="json")), workspace_id, number),
        )


async def shown_rounds(
    pool: ConnectionPool, workspace_id: str, repository: Path, latest: WorkspaceReview | None
) -> list[ReviewRound]:
    """The workspace's rounds, the oldest first; *latest* is the factory's, for a workspace without recorded ones.

    *repository* holds the reviewed code a translation is made with.
    """
    rows = await asyncio.to_thread(_rows, pool, workspace_id)
    if not rows:
        return [] if latest is None else [_unrecorded_round(pool, workspace_id, repository, latest)]
    return [_shown_round(pool, row, repository, is_last=index == len(rows) - 1) for index, row in enumerate(rows)]


def _rows(pool: ConnectionPool, workspace_id: str) -> list[dict]:
    with pool.connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
        return cursor.execute("SELECT * FROM workspace_reviews WHERE workspace_id = %s ORDER BY number", (workspace_id,)).fetchall()


def _shown_round(pool: ConnectionPool, row: dict, repository: Path, *, is_last: bool) -> ReviewRound:
    findings = _stored_findings(row)
    translation = _stored_translation(row, findings)
    key = (row["workspace_id"], row["number"])
    if translation is None and findings:
        _translate_once(pool, key, findings, repository, row["reviewed_tree"])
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
        findings=_shown_findings(findings, translation),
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
        findings=_shown_findings(review.findings, translation),
    )


def _shown_findings(findings: list[WorkspaceFinding], translation: FindingTranslation | None) -> list[ReviewFinding]:
    """The *findings* in the reviewer's order, translated as far as *translation* names them."""
    translations = [] if translation is None else translation.translations
    translated_by_id = {translated.finding: translated for translated in translations}
    return [_shown_finding(finding, translated_by_id.get(finding.id)) for finding in findings]


def _shown_finding(finding: WorkspaceFinding, translated: TranslatedFinding | None) -> ReviewFinding:
    display_texts = {"problem": None, "implications": []}
    if translated is not None:
        display_texts = {"problem": translated.problem, "implications": translated.implications}
    return ReviewFinding.model_validate(finding.model_dump() | display_texts)


def _translate_once(
    pool: ConnectionPool, key: tuple[str, int], findings: list[WorkspaceFinding], repository: Path, reviewed_tree: str | None
) -> None:
    """Start the round's translation unless one is under way or failed within `RETRY_SECONDS`."""
    if key in _translating or time.monotonic() - _failed_at.get(key, -RETRY_SECONDS) < RETRY_SECONDS:
        return
    _translating[key] = asyncio.create_task(_translate(pool, key, findings, repository, reviewed_tree))


async def _translate(
    pool: ConnectionPool, key: tuple[str, int], findings: list[WorkspaceFinding], repository: Path, reviewed_tree: str | None
) -> None:
    try:
        translation = await review_translations.translate(findings, repository, reviewed_tree)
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
