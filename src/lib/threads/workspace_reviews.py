"""Every review of a workspace and what its agent made of the findings (contract workspace-reviews).

- Owns the table `workspace_reviews`: one round per started review, numbered per workspace. The factory keeps only the latest
  review, so a round is recorded as it starts and ends (`lib.threads.thread_workspaces`, `lib.threads.workspace_follow_ups`)
- The agent reports per finding whether it fixed or rejected it (its tool `report_fixes`, `record_fix`). Findings are numbered
  from 1 in the order the reviewer gave them, which is how the agent is told them
- `shown_rounds` answers them for the UI. It never waits for a summary: the first call for a round without one has the cheap
  model write it (`lib.model_access.genai_host.ask_cheap_model`), a later one carries it
  - It is stored with the round. Without an answer of the model a call after `RETRY_SECONDS` asks again
- A workspace reviewed before rounds were recorded shows the factory's latest review as its only round, without a summary

What is not `async` here blocks on the database: the event loop calls it through `asyncio.to_thread`.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import TYPE_CHECKING, Literal

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.model_access import genai_host

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from lib.factory_client.factory_workspaces import WorkspaceReview

log = logging.getLogger(__name__)

RETRY_SECONDS = 300.0
Severity = Literal["blocker", "major", "minor"]
_FINDING = re.compile(r"^(?P<place>\S+?(?::\d+(?:-\d+)?)?) (?P<severity>blocker|major|minor): (?P<text>.+)$", re.DOTALL)
_TITLE_LINE = re.compile(r"^\W*(\d+)\s*[:.)]\s*(\S.*)$")
DIGEST_REQUEST = (
    "tldr: {review}\n\nAnswer in plain text without Markdown: first one short sentence that sums up the review for a busy reader, "
    "then per finding one line `<its number>: <the problem in at most 12 plain words>`."
)


class NoReviewToAnswer(Exception):
    """The workspace has no ended review with findings, or not the ones the agent names."""


class ReviewFinding(BaseModel):
    """One finding. `place`: file with its line; `title`: the problem in a few words, None until the cheap model wrote it."""

    severity: Severity | None
    place: str | None
    text: str
    title: str | None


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

    - `state`: `failed` when the review broke off
    - `summary`: the review in one sentence; `is_summarizing` while the cheap model writes it
    - `fix`: None until the agent reported it, for good when it never does
    - Times are None for a review of before rounds were recorded
    """

    number: int
    state: Literal["running", "done", "failed"]
    verdict: Literal["approve", "changes"] | None
    started_at: str | None
    ended_at: str | None
    summary: str | None = None
    is_summarizing: bool = False
    findings: list[ReviewFinding]
    fix: ReviewFix | None = None
    fixed_at: str | None = None


class _Digest(BaseModel):
    """The cheap model's short version; `titles` by the finding's number."""

    summary: str
    titles: dict[int, str]


_writing: dict[tuple[str, int], asyncio.Task[None]] = {}
_failed_at: dict[tuple[str, int], float] = {}  # monotonic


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
    verdict, findings = (None, []) if review is None else (review.verdict, review.findings)
    with pool.connection() as connection:
        connection.execute(
            "UPDATE workspace_reviews SET ended_at = now(), verdict = %s, findings = %s WHERE workspace_id = %s AND ended_at IS NULL"
            " AND number = (SELECT max(number) FROM workspace_reviews WHERE workspace_id = %s)",
            (verdict, Jsonb(findings), workspace_id, workspace_id),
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


async def shown_rounds(pool: ConnectionPool, workspace_id: str, latest: WorkspaceReview | None) -> list[ReviewRound]:
    """The workspace's rounds, the oldest first; *latest* is the factory's, for a workspace without recorded ones."""
    rows = await asyncio.to_thread(_rows, pool, workspace_id)
    if not rows:
        return [] if latest is None else [_unrecorded_round(latest)]
    return [_shown_round(pool, row, is_last=index == len(rows) - 1) for index, row in enumerate(rows)]


def _rows(pool: ConnectionPool, workspace_id: str) -> list[dict]:
    with pool.connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
        return cursor.execute("SELECT * FROM workspace_reviews WHERE workspace_id = %s ORDER BY number", (workspace_id,)).fetchall()


def _shown_round(pool: ConnectionPool, row: dict, *, is_last: bool) -> ReviewRound:
    findings: list[str] = row["findings"]
    digest = None if row["digest"] is None else _Digest.model_validate(row["digest"])
    key = (row["workspace_id"], row["number"])
    if digest is None and findings:
        _write_digest_once(pool, key, findings)
    is_running = row["ended_at"] is None and is_last
    return ReviewRound(
        number=row["number"],
        state="done" if row["verdict"] else "running" if is_running else "failed",
        verdict=row["verdict"],
        started_at=row["started_at"].isoformat(),
        ended_at=row["ended_at"] and row["ended_at"].isoformat(),
        summary=None if digest is None else digest.summary,
        is_summarizing=key in _writing,
        findings=[_parsed(text, None if digest is None else digest.titles.get(number)) for number, text in enumerate(findings, 1)],
        fix=row["fix"] and ReviewFix.model_validate(row["fix"]),
        fixed_at=row["fixed_at"] and row["fixed_at"].isoformat(),
    )


def _unrecorded_round(review: WorkspaceReview) -> ReviewRound:
    return ReviewRound(
        number=1,
        state="done" if review.verdict else "running" if review.state == "running" else "failed",
        verdict=review.verdict,
        started_at=None,
        ended_at=None,
        findings=[_parsed(text, None) for text in review.findings],
    )


def _parsed(finding: str, title: str | None) -> ReviewFinding:
    """The reviewer writes `path:line severity: text`; anything else is shown as it is."""
    match = _FINDING.match(finding)
    if match is None:
        return ReviewFinding(severity=None, place=None, text=finding, title=title)
    return ReviewFinding.model_validate({**match.groupdict(), "title": title})


def _write_digest_once(pool: ConnectionPool, key: tuple[str, int], findings: list[str]) -> None:
    if key in _writing or time.monotonic() - _failed_at.get(key, -RETRY_SECONDS) < RETRY_SECONDS:
        return
    _writing[key] = asyncio.create_task(_write_digest(pool, key, findings))


async def _write_digest(pool: ConnectionPool, key: tuple[str, int], findings: list[str]) -> None:
    review = "\n".join(f"{number}. {finding}" for number, finding in enumerate(findings, 1))
    try:
        digest = _read_digest(await genai_host.ask_cheap_model(DIGEST_REQUEST.format(review=review)))
        if digest is None:
            raise UpstreamContractError("The cheap model answered without a summary")
        await asyncio.to_thread(_store_digest, pool, key, digest)
        _failed_at.pop(key, None)
    except (UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable) as exc:
        log.warning("Review %s of workspace %s is shown without its summary: %s", key[1], key[0], exc)
        _failed_at[key] = time.monotonic()
    finally:
        del _writing[key]


def _read_digest(answer: str) -> _Digest | None:
    """The summary is the first line without a number; numbered lines are titles. None when there is no summary."""
    summary = None
    titles: dict[int, str] = {}
    for line in filter(None, map(str.strip, answer.splitlines())):
        if match := _TITLE_LINE.match(line):
            titles[int(match[1])] = match[2]
        elif summary is None:
            summary = line
    return None if summary is None else _Digest(summary=summary, titles=titles)


def _store_digest(pool: ConnectionPool, key: tuple[str, int], digest: _Digest) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE workspace_reviews SET digest = %s WHERE workspace_id = %s AND number = %s",
            (Jsonb(digest.model_dump(mode="json")), *key),
        )
