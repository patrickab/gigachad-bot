"""What a session's agent reports of its work: every report is an entry of the session's log, the newest its briefing.

Every report belongs to a topic, whose few lines of history it rewrites: they stand for the reports the user has seen.

Decisions live on their own: a report opens them, and they wait until a message of the user answers them, the user
rejects them or a report settles them.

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


REJECTED = "Rejected"
"""The answer of a decision the user closed without deciding it."""


class Decision(ContractModel):
    """What waits for the user; `code`, its reference point in the chat, tells a decision (`D4`), question (`Q2`) or to-do (`A5`)."""

    code: str
    question: str
    background: str = ""
    """What the line leaves open, empty when it says all."""
    options: list[str] = Field(default_factory=list)
    """What to choose from, empty for yes or no and for what the user answers in their own words."""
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
    topic: str = ""
    history: list[str] = Field(default_factory=list)
    """The topic's whole history in short lines, in place of the one before; empty leaves that as it is."""
    decisions: list[Decision] = Field(default_factory=list)
    settled: list[SettledDecision] = Field(default_factory=list)


@dataclass(frozen=True)
class SessionLogEntry:
    __pydantic_config__ = ContractModel.model_config

    at: datetime
    status: str
    done: str
    answered_at: datetime | None
    topic: str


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
    topic: str


@dataclass(frozen=True)
class SessionTopic:
    """What the session did on one subject, in the few lines its agent keeps of it."""

    __pydantic_config__ = ContractModel.model_config

    title: str
    history: list[str]
    updated_at: datetime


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
INSERT INTO thread_decisions AS known (thread_id, code, question, background, options, recommendation, about, topic)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (thread_id, code) DO UPDATE SET
    question = excluded.question,
    background = excluded.background,
    options = excluded.options,
    recommendation = excluded.recommendation,
    about = excluded.about,
    topic = excluded.topic,
    asked_at = CASE WHEN known.question = excluded.question THEN known.asked_at ELSE now() END,
    answer = CASE WHEN known.question = excluded.question THEN known.answer ELSE '' END,
    answered_at = CASE WHEN known.question = excluded.question THEN known.answered_at END,
    is_rejection_untold = known.is_rejection_untold AND known.question = excluded.question
"""

_REWRITE_TOPIC = """
INSERT INTO thread_topics (thread_id, title, history) VALUES (%s, %s, %s)
ON CONFLICT (thread_id, title) DO UPDATE SET history = excluded.history, updated_at = now()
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
        topic = _clean(report.topic)
        try:
            with self._pool.connection() as connection, connection.transaction():
                connection.execute(
                    "INSERT INTO thread_log_entries (thread_id, status, done, topic) VALUES (%s, %s, %s, %s)",
                    (thread_id, _clean(report.status), _clean(report.done), topic),
                )
                if topic and report.history:
                    history = Jsonb([_clean(line) for line in report.history])
                    connection.execute(_REWRITE_TOPIC, (thread_id, topic, history))
                for decision in report.decisions:
                    options = Jsonb([_clean(option) for option in decision.options])
                    texts = (_clean(decision.code), _clean(decision.question), _clean(decision.background))
                    rest = (_clean(decision.recommendation), _clean(decision.about))
                    connection.execute(_ASK, (thread_id, *texts, options, *rest, topic))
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
                    "UPDATE thread_decisions SET answer = %s, answered_at = now(), is_rejection_untold = false"
                    " WHERE thread_id = %s AND code = %s",
                    (answer, thread_id, code),
                )
            noted = connection.execute(
                "UPDATE thread_log_entries SET answered_at = now() WHERE thread_id = %s AND answered_at IS NULL",
                (thread_id,),
            )
            if noted.rowcount > 0 or answers:
                announce_change(connection, thread_id)

    def mark_seen(self, thread_id: str, until: datetime) -> None:
        """The user has read the reports up to `until`; one that arrived since stays news."""
        with self._pool.connection() as connection, connection.transaction():
            noted = connection.execute(
                "UPDATE thread_log_entries SET answered_at = now()"
                " WHERE thread_id = %s AND answered_at IS NULL AND at <= %s",
                (thread_id, until),
            )
            if noted.rowcount > 0:
                announce_change(connection, thread_id)

    def reject(self, thread_id: str, code: str, asked_at: datetime) -> None:
        """Close an open decision without an answer; the agent learns of it with the user's next message.

        Another question asked under the code after `asked_at` stays open.
        """
        with self._pool.connection() as connection, connection.transaction():
            rejected = connection.execute(
                "UPDATE thread_decisions SET answer = %s, answered_at = now(), is_rejection_untold = true"
                " WHERE thread_id = %s AND code = %s AND asked_at = %s AND answered_at IS NULL",
                (REJECTED, thread_id, code, asked_at),
            )
            if rejected.rowcount > 0:
                announce_change(connection, thread_id)

    def take_untold_rejections(self, thread_id: str, message: str) -> list[str]:
        """The codes of the rejected decisions the agent does not know of, which count as told from now on.

        Without those the user's `message` answers after all.
        """
        with self._pool.connection() as connection, connection.transaction():
            answered = list(_answers_in(_clean(message), _questions(connection, thread_id)))
            rows = connection.execute(
                "UPDATE thread_decisions SET is_rejection_untold = false"
                " WHERE thread_id = %s AND is_rejection_untold AND NOT code = ANY(%s) RETURNING code",
                (thread_id, answered),
            ).fetchall()
        return sorted(code for (code,) in rows)

    def restore_untold_rejections(self, thread_id: str, codes: list[str]) -> None:
        """The message that told them never reached the agent."""
        with self._pool.connection() as connection:
            connection.execute(
                "UPDATE thread_decisions SET is_rejection_untold = true"
                " WHERE thread_id = %s AND code = ANY(%s) AND answer = %s",
                (thread_id, codes, REJECTED),
            )

    def forget_told_rejections(self, thread_id: str) -> None:
        """Turns were removed, maybe the one that told a rejection: the next message tells every one again."""
        with self._pool.connection() as connection:
            connection.execute(
                "UPDATE thread_decisions SET is_rejection_untold = true WHERE thread_id = %s AND answer = %s",
                (thread_id, REJECTED),
            )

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
                "SELECT at, status, done, answered_at, topic FROM thread_log_entries WHERE thread_id = %s ORDER BY seq DESC",
                (thread_id,),
            ).fetchall()
        return [SessionLogEntry(*row) for row in rows]

    def decisions(self, thread_id: str) -> list[SessionDecision]:
        """Every decision the thread's agent ever asked for, oldest first."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT code, question, background, options, recommendation, about, asked_at, answer, answered_at, topic"
                " FROM thread_decisions WHERE thread_id = %s ORDER BY asked_at, length(code), code",
                (thread_id,),
            ).fetchall()
        return [SessionDecision(*row) for row in rows]

    def topics(self, thread_id: str) -> list[SessionTopic]:
        """The thread's topics, the last reported on first."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT title, history, updated_at FROM thread_topics WHERE thread_id = %s ORDER BY updated_at DESC, title",
                (thread_id,),
            ).fetchall()
        return [SessionTopic(*row) for row in rows]

    def briefings(self, thread_ids: list[str]) -> dict[str, Briefing]:
        """The briefing of each thread that has a report."""
        with self._pool.connection() as connection:
            rows = connection.execute(_BRIEFINGS, (thread_ids,)).fetchall()
        return {thread_id: Briefing(*briefing) for thread_id, *briefing in rows}
