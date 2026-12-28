"""Every review of a workspace and what its agent made of the findings (contract workspace-reviews).

- Owns the table `workspace_reviews`: one round per started review, numbered per workspace. The factory keeps only the latest
  review, so a round is recorded as it starts and ends (`lib.threads.thread_workspaces`, `lib.threads.workspace_follow_ups`)
- The agent reports per finding whether it fixed or rejected it (its tool `report_fixes`, `record_fix`). Findings are numbered
  from 1 in the order the reviewer gave them, which is how the agent is told them
- A review that failed judged nothing: its round keeps the reason, without a verdict and findings
- A round's findings are stored as objects; those of older rounds are lines, read by `WorkspaceFinding.of_line`
- `shown_rounds` answers them for the UI. It never waits for a summary: the first call for a round without one has the cheap
  model write it (`lib.model_access.genai_host.ask_cheap_model`), a later one carries it
  - It is stored with the round. Without an answer of the model a call after `RETRY_SECONDS` asks again
- A workspace reviewed before rounds were recorded shows the factory's latest review as its only round. Its summary lives in
  memory only, as there is no row to store it in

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

from lib.factory_client.factory_workspaces import WorkspaceFinding
from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.model_access import genai_host

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from lib.factory_client.factory_workspaces import WorkspaceReview

log = logging.getLogger(__name__)

RETRY_SECONDS = 300.0
# A finding's number stands alone or before its problem's label: a numbered consequence is none
_NUMBER_LINE = re.compile(r"^\**(\d+)\**[.:)]\**\s*((?:\**problem\b.*)?)$", re.IGNORECASE)
_LABEL_LINE = re.compile(r"^\**(summary|problem|implications?)\**:\**\s*(.*)$", re.IGNORECASE)
_ITEM_MARK = re.compile(r"^(?:[-*]|\d+[.)])\s+")
DIGEST_REQUEST = """\
tldr: {review}

tldr means: focus on what matters most, find the true signal, simplify and clarify, reduce it to the most crucial aspect.
The reader follows several agents at once and skims this between other work. The full text is one click away, so leave detail out.

Answer in exactly this form, without Markdown headings or bold:
Summary: <the review in one short sentence>
1.
Problem: <what is wrong, 1 sentence, 2 only if needed>
Implication: <what the user or developer notices because of it, 1 sentence>

- One numbered block per finding, with the finding's own number, none left out
- `Implication:` is one sentence. Only for separate consequences leave its line empty and write 2 or 3 `- ` bullets below, never both
- At most 20 words per sentence, in plain and specific language: clear, not quotable
- Test every word: would the reader decide differently without it? If not, cut it
- Say what goes wrong in terms of behavior. Name a function or file only when the sentence makes no sense without it, then in backticks
- No fix proposals, no filler, no hedging, no semicolons, no dashes as punctuation
- Only what the review says. When it names no consequence, as for unused code, leave the `Implication:` line out"""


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


class _ShortFinding(BaseModel):
    problem: str
    implications: list[str]


class _Digest(BaseModel):
    """The cheap model's short version; `findings` by their number."""

    summary: str
    findings: dict[int, _ShortFinding]


_writing: dict[tuple[str, int], asyncio.Task[None]] = {}
_failed_at: dict[tuple[str, int], float] = {}  # monotonic
_UNRECORDED = 0  # the number in these keys of a review that has no row
_unrecorded_digests: dict[str, tuple[list[str], _Digest]] = {}  # by workspace, with the findings it is of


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
    with pool.connection() as connection:
        connection.execute(
            "UPDATE workspace_reviews SET ended_at = now(), verdict = %s, findings = %s, failure = %s"
            " WHERE workspace_id = %s AND ended_at IS NULL"
            " AND number = (SELECT max(number) FROM workspace_reviews WHERE workspace_id = %s)",
            (verdict, stored_findings, failure, workspace_id, workspace_id),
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
        return [] if latest is None else [_unrecorded_round(pool, workspace_id, latest)]
    return [_shown_round(pool, row, is_last=index == len(rows) - 1) for index, row in enumerate(rows)]


def _rows(pool: ConnectionPool, workspace_id: str) -> list[dict]:
    with pool.connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
        return cursor.execute("SELECT * FROM workspace_reviews WHERE workspace_id = %s ORDER BY number", (workspace_id,)).fetchall()


def _shown_round(pool: ConnectionPool, row: dict, *, is_last: bool) -> ReviewRound:
    findings = _stored_findings(row)
    digest = _stored_digest(row)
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
        failure=row["failure"],
        summary=None if digest is None else digest.summary,
        is_summarizing=key in _writing,
        findings=_shown_findings(findings, digest),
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


def _stored_digest(row: dict) -> _Digest | None:
    """None also for one of the former shape, with titles only: it is written anew."""
    return _Digest.model_validate(row["digest"]) if row["digest"] and "findings" in row["digest"] else None


def _unrecorded_round(pool: ConnectionPool, workspace_id: str, review: WorkspaceReview) -> ReviewRound:
    digested, digest = _unrecorded_digests.get(workspace_id, ([], None))
    if digested != [finding.text for finding in review.findings]:
        digest = None
    key = (workspace_id, _UNRECORDED)
    if digest is None and review.verdict and review.findings:
        _write_digest_once(pool, key, review.findings)
    return ReviewRound(
        number=1,
        state="done" if review.verdict else "running" if review.state == "running" else "failed",
        verdict=review.verdict,
        started_at=None,
        ended_at=None,
        failure=review.failure,
        summary=None if digest is None else digest.summary,
        is_summarizing=key in _writing,
        findings=_shown_findings(review.findings, digest),
    )


def _shown_findings(findings: list[WorkspaceFinding], digest: _Digest | None) -> list[ReviewFinding]:
    """The *findings* with their short versions, as far as *digest* has them."""
    short_versions = {} if digest is None else digest.findings
    return [_shown_finding(finding, short_versions.get(number)) for number, finding in enumerate(findings, 1)]


def _shown_finding(finding: WorkspaceFinding, short: _ShortFinding | None) -> ReviewFinding:
    shortened = {"problem": None, "implications": []} if short is None else short.model_dump()
    return ReviewFinding.model_validate(finding.model_dump() | shortened)


def _write_digest_once(pool: ConnectionPool, key: tuple[str, int], findings: list[WorkspaceFinding]) -> None:
    if key in _writing or time.monotonic() - _failed_at.get(key, -RETRY_SECONDS) < RETRY_SECONDS:
        return
    _writing[key] = asyncio.create_task(_write_digest(pool, key, [finding.text for finding in findings]))


async def _write_digest(pool: ConnectionPool, key: tuple[str, int], findings: list[str]) -> None:
    review = "\n".join(f"{number}. {finding}" for number, finding in enumerate(findings, 1))
    try:
        digest = _read_digest(await genai_host.ask_cheap_model(DIGEST_REQUEST.replace("{review}", review)), len(findings))
        if digest is None:
            raise UpstreamContractError("The cheap model answered in another form")
        if key[1] == _UNRECORDED:
            _unrecorded_digests[key[0]] = (findings, digest)
        else:
            await asyncio.to_thread(_store_digest, pool, key, digest)
        _failed_at.pop(key, None)
    except (UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable) as exc:
        log.warning("Review %s of workspace %s is shown without its summary: %s", key[1], key[0], exc)
        _failed_at[key] = time.monotonic()
    finally:
        del _writing[key]


def _read_digest(answer: str, finding_count: int) -> _Digest | None:
    """The answer to `DIGEST_REQUEST`, read leniently: bold or bulleted labels and a label beside its number are fine.

    A finding without a problem is left out, so its full text is shown. None without a summary or any of the
    `finding_count` findings.
    """
    summary = ""
    problems: dict[int, str] = {}
    implications: dict[int, list[str]] = {}
    number, label = 0, "summary"
    for raw in answer.splitlines():
        line = raw.strip().lstrip("#").lstrip()
        if match := _NUMBER_LINE.match(line):
            number, label, line = int(match[1]), "problem", match[2]
        line = _ITEM_MARK.sub("", line)
        if match := _LABEL_LINE.match(line):
            label, line = match[1].lower(), match[2]
        line = line.strip()
        if not line:
            continue
        if label == "summary":
            summary = f"{summary} {line}".lstrip()
        elif label == "problem":
            problems[number] = f"{problems.get(number, '')} {line}".lstrip()
        else:
            implications.setdefault(number, []).append(line)
    findings = {
        number: _ShortFinding(problem=text, implications=implications.get(number, []))
        for number, text in problems.items()
        if 1 <= number <= finding_count
    }
    return _Digest(summary=summary, findings=findings) if summary and findings else None


def _store_digest(pool: ConnectionPool, key: tuple[str, int], digest: _Digest) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE workspace_reviews SET digest = %s WHERE workspace_id = %s AND number = %s",
            (Jsonb(digest.model_dump(mode="json")), *key),
        )
