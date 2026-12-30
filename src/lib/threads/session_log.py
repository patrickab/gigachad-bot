"""What a session's agent reports of its work: every report is an entry of the session's log, the newest its briefing.

Decisions live on their own: a report opens them, and they wait until a message of the user answers them or a report
settles them.

What landed is not in here: the factory's own records tell it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime  # noqa: TC003 - Pydantic resolves it at runtime
from typing import TYPE_CHECKING

import psycopg
from psycopg.types.json import Jsonb
from pydantic import Field

from lib.foundation.upstream import ContractModel
from lib.threads.thread_owners import ThreadNotOwned, announce_change

if TYPE_CHECKING:
    from psycopg import Connection
    from psycopg_pool import ConnectionPool

_NUL = "\0"

ANSWER_ARROW = " → "
"""Between a decision and its answer in a message; the composer writes it, `features/threads/decisionAnswers.ts` of the frontend."""


class Decision(ContractModel):
    """A question only the user can answer; `code` is its reference point in the chat, such as `D4`."""

    code: str
    question: str
    background: str
    options: list[str] = Field(default_factory=list)
    """What to choose from, empty for a question the user answers in their own words."""
    recommendation: str = ""
    about: str = ""
    """The factory record it belongs to, such as `plan-3`."""


class SettledDecision(ContractModel):
    """A decision that no longer waits: what the user decided in the chat, or why it is moot."""

    code: str
    answer: str


class SessionReport(ContractModel):
    """One report: where the session stands, what got done since the last one and which decisions opened or closed."""

    status: str
    done: str = ""
    decisions: list[Decision] = Field(default_factory=list)
    settled: list[SettledDecision] = Field(default_factory=list)


@dataclass(frozen=True)
class SessionLogEntry:
    __pydantic_config__ = ContractModel.model_config

    at: datetime
    status: str
    done: str
    answered_at: datetime | None


@dataclass(frozen=True)
class SessionDecision:
    """A decision with what became of it: open until `answered_at` is set."""

    __pydantic_config__ = ContractModel.model_config

    code: str
    question: str
    background: str
    options: list[str]
    recommendation: str
    about: str
    asked_at: datetime
    answer: str
    answered_at: datetime | None


@dataclass(frozen=True)
class Briefing:
    """A session's newest report and how many of its decisions wait."""

    __pydantic_config__ = ContractModel.model_config

    at: datetime
    status: str
    answered_at: datetime | None
    open_decisions: int


class UnknownDecision(ValueError):
    """A report settles codes the thread has no decision for."""


# The same question asked again keeps its answer, another question under the code opens it anew.
_ASK = """
INSERT INTO thread_decisions AS known (thread_id, code, question, background, options, recommendation, about)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (thread_id, code) DO UPDATE SET
    question = excluded.question,
    background = excluded.background,
    options = excluded.options,
    recommendation = excluded.recommendation,
    about = excluded.about,
    asked_at = CASE WHEN known.question = excluded.question THEN known.asked_at ELSE now() END,
    answer = CASE WHEN known.question = excluded.question THEN known.answer ELSE '' END,
    answered_at = CASE WHEN known.question = excluded.question THEN known.answered_at END
"""

_BRIEFINGS = """
SELECT thread_id, at, status, answered_at, (
    SELECT count(*) FROM thread_decisions decision
    WHERE decision.thread_id = newest.thread_id AND decision.answered_at IS NULL
)
FROM (
    SELECT DISTINCT ON (thread_id) thread_id, at, status, answered_at
    FROM thread_log_entries WHERE thread_id = ANY(%s) ORDER BY thread_id, seq DESC
) newest
"""


def _clean(text: str) -> str:
    """PostgreSQL refuses NUL characters in text and jsonb."""
    return text.replace(_NUL, "")


def _questions(connection: Connection, thread_id: str) -> dict[str, str]:
    """Every decision's question by code, answered ones included."""
    rows = connection.execute("SELECT code, question FROM thread_decisions WHERE thread_id = %s", (thread_id,)).fetchall()
    return dict(rows)


def _answers_in(text: str, questions: dict[str, str]) -> dict[str, str]:
    """The answers by code: a line of `text` that starts with a decision's code and question, the last one counts."""
    answers = {}
    for code, question in questions.items():
        asked = f"{code} {question}{ANSWER_ARROW}"
        given = [line.removeprefix(asked).strip() for line in text.splitlines() if line.startswith(asked)]
        answered = [answer for answer in given if answer]
        if answered:
            answers[code] = answered[-1]
    return answers


def _settle_open(connection: Connection, thread_id: str, settled: dict[str, str]) -> None:
    """Close what the agent says is settled; an answer the user gave stays."""
    questions = _questions(connection, thread_id)
    unknown = [code for code in settled if code not in questions]
    if unknown:
        raise UnknownDecision(f"No decision {', '.join(unknown)} to settle, this session has: {', '.join(questions) or 'none'}")
    for code, answer in settled.items():
        connection.execute(
            "UPDATE thread_decisions SET answer = %s, answered_at = now()"
            " WHERE thread_id = %s AND code = %s AND answered_at IS NULL",
            (answer, thread_id, code),
        )


class SessionLogs:
    """The logs of every thread; whether the user owns a thread is for the caller to check."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def add(self, thread_id: str, report: SessionReport) -> None:
        """Append the report; decisions it does not name stay as they are.

        `ThreadNotOwned` when no user owns the thread, `UnknownDecision` when it settles one never asked: nothing is kept.
        """
        try:
            with self._pool.connection() as connection, connection.transaction():
                connection.execute(
                    "INSERT INTO thread_log_entries (thread_id, status, done) VALUES (%s, %s, %s)",
                    (thread_id, _clean(report.status), _clean(report.done)),
                )
                for decision in report.decisions:
                    options = Jsonb([_clean(option) for option in decision.options])
                    texts = (_clean(decision.code), _clean(decision.question), _clean(decision.background))
                    rest = (_clean(decision.recommendation), _clean(decision.about))
                    connection.execute(_ASK, (thread_id, *texts, options, *rest))
                _settle_open(connection, thread_id, {_clean(item.code): _clean(item.answer) for item in report.settled})
                announce_change(connection, thread_id)
        except psycopg.errors.ForeignKeyViolation as exc:
            raise ThreadNotOwned(thread_id) from exc

    def note_message(self, thread_id: str, text: str) -> None:
        """The user wrote `text` to the session: they know what it reported so far, and answered the decisions it names.

        A later answer replaces an earlier one.
        """
        with self._pool.connection() as connection, connection.transaction():
            answers = _answers_in(_clean(text), _questions(connection, thread_id))
            for code, answer in answers.items():
                connection.execute(
                    "UPDATE thread_decisions SET answer = %s, answered_at = now() WHERE thread_id = %s AND code = %s",
                    (answer, thread_id, code),
                )
            noted = connection.execute(
                "UPDATE thread_log_entries SET answered_at = now() WHERE thread_id = %s AND answered_at IS NULL",
                (thread_id,),
            )
            if noted.rowcount > 0 or answers:
                announce_change(connection, thread_id)

    def withdraw_message(self, thread_id: str, text: str) -> None:
        """The agent never read `text`: the decisions it answered are open again, unless they were answered anew since."""
        with self._pool.connection() as connection, connection.transaction():
            answers = _answers_in(_clean(text), _questions(connection, thread_id))
            for code, answer in answers.items():
                connection.execute(
                    "UPDATE thread_decisions SET answer = '', answered_at = NULL"
                    " WHERE thread_id = %s AND code = %s AND answer = %s",
                    (thread_id, code, answer),
                )
            if answers:
                announce_change(connection, thread_id)

    def entries(self, thread_id: str) -> list[SessionLogEntry]:
        """The thread's entries, newest first."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT at, status, done, answered_at FROM thread_log_entries WHERE thread_id = %s ORDER BY seq DESC",
                (thread_id,),
            ).fetchall()
        return [SessionLogEntry(*row) for row in rows]

    def decisions(self, thread_id: str) -> list[SessionDecision]:
        """Every decision the thread's agent ever asked for, oldest first."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT code, question, background, options, recommendation, about, asked_at, answer, answered_at"
                " FROM thread_decisions WHERE thread_id = %s ORDER BY asked_at, length(code), code",
                (thread_id,),
            ).fetchall()
        return [SessionDecision(*row) for row in rows]

    def briefings(self, thread_ids: list[str]) -> dict[str, Briefing]:
        """The briefing of each thread that has a report."""
        with self._pool.connection() as connection:
            rows = connection.execute(_BRIEFINGS, (thread_ids,)).fetchall()
        return {thread_id: Briefing(*briefing) for thread_id, *briefing in rows}
