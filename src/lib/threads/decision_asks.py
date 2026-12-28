"""Decision asks and "Decided for you" entries: their store, validation and delivery (contract decision-asks-api).

- Provides the request models with every validation rule of the contract, and create/answer/record/overrule functions:
  `routes/decisions.py` serves them over HTTP, the only way in: no agent tool calls them
- Consumes PostgreSQL (`db/schema/0022_decision_asks.sql`, host-wide: no user column)
  and `lib.factory_client.factory_cli.factory_call`: `tasks.message`/`waves.message` deliver,
  `decisions.list` supplies the factory's decisions of a session
- Without task and wave the session's thread gets the text as injected context (`lib.threads.engine`), its turn placed by
  `lib.threads.thread_workspaces`. The session is the origin the UI passes: the thread's harness session id, else its thread id
- An answer or overrule is stored first, then delivered; a refused or failed delivery keeps it and records `failed` with
  the reason. A session that is no thread of the app, such as one still open in a terminal, stays `pending`: nothing sends
  it later. The engine lists those sessions too, so only a thread registered to a user counts
- Factory decisions are not stored here; their overrules are, under the entry id `factory:<key>`. A `decisions.list`
  entry is a settled notice (`card`) or, once agent-factory's `decisions.record` exists, `onBehalf: {what, alternative}`
- No model call anywhere: answers and corrections pass on as the owner wrote them
- Only this module writes these tables. Each write that changes the open asks or the decided entries sends a Postgres
  NOTIFY on `DECISIONS_CHANNEL` (payload: `asks` or `decided`) in its own transaction; `decision_changes` listens and
  `backend.thread_feed` relays it to the sockets. An ask's delivery sends none: the open asks do not show it
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Self
import uuid

from psycopg import Connection
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, model_validator
from pydantic.alias_generators import to_camel

from lib.factory_client import factory_cli
from lib.factory_client.generated_models import ListedDecision, ListedDecisions
from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.previews.preview_runtime import PreviewError
from lib.storage.postgres_pool import get_postgres_pool, listen
from lib.threads import engine, spare_threads, thread_owners, thread_workspaces

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

Delivery = Literal["sent", "pending", "failed"]
DecisionList = Literal["asks", "decided"]

DECISIONS_CHANNEL = "decisions_changed"

RECORDED_PREFIX = "recorded:"
FACTORY_PREFIX = "factory:"
FACTORY_DECIDED_BY = "supervisor"
# What a refused or unreachable delivery raises: the delivery records `failed`, the answer stays stored.
DELIVERY_FAILURES = (
    factory_cli.FactoryCallError,
    factory_cli.FactoryPluginMissing,
    UpstreamUnavailable,
    UpstreamContractError,
    UpstreamRequestFailed,
    engine.ThreadNotFound,
    thread_workspaces.WorkspaceEnded,
    PreviewError,
)


class DecisionNotFound(LookupError):
    """No ask or entry has this id."""


class DecisionAlreadySettled(RuntimeError):
    """The ask is answered or the entry overruled already: each happens at most once."""


class InvalidAnswer(ValueError):
    """The answer does not fit the ask: an option index out of range."""


class _Model(BaseModel):
    """camelCase JSON as the contract writes it."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, frozen=True)


class _Request(_Model):
    model_config = ConfigDict(extra="forbid")


def _require_text(value: str, name: str) -> None:
    if not value.strip():
        raise ValueError(f"{name} must not be empty")


def _require_one_line(value: str, name: str) -> None:
    _require_text(value, name)
    if "\n" in value or "\r" in value:
        raise ValueError(f"{name} must be one line")


class Asker(_Model):
    """The session, wave or task that asks or decides; at least one is set."""

    session: str | None = None
    wave: str | None = None
    task: str | None = None

    @model_validator(mode="after")
    def _names_someone(self) -> Self:
        if self.session is None and self.wave is None and self.task is None:
            raise ValueError("asker needs at least one of session, wave or task")
        return self


class AskOption(_Model):
    label: str
    implications: str
    recommended: bool


class NewAsk(_Request):
    question: str
    problem: str
    implications: str
    options: list[AskOption]
    default: str | None = None
    asker: Asker

    @model_validator(mode="after")
    def _is_well_formed(self) -> Self:
        _require_one_line(self.question, "question")
        _require_text(self.problem, "problem")
        if len(self.options) < 2:
            raise ValueError("an ask needs at least two options")
        labels = [option.label for option in self.options]
        for label in labels:
            _require_text(label, "an option's label")
        if len(set(labels)) != len(labels):
            raise ValueError("option labels must be unique")
        recommended_count = sum(option.recommended for option in self.options)
        if recommended_count != 1:
            raise ValueError(f"exactly one option must be recommended, got {recommended_count}")
        if self.default is not None and self.default not in labels:
            raise ValueError(f"default {self.default!r} is no option's label")
        return self


class AnswerRequest(_Request):
    """Exactly one of `option` (an index into the ask's options) or `text` (the owner's own answer)."""

    option: int | None = None
    text: str | None = None

    @model_validator(mode="after")
    def _gives_one(self) -> Self:
        if (self.option is None) == (self.text is None):
            raise ValueError("give exactly one of option or text")
        if self.text is not None:
            _require_text(self.text, "text")
        return self


class AskAnswer(_Model):
    option: int | None
    text: str
    at: datetime


class Ask(_Model):
    id: str
    at: datetime
    question: str
    problem: str
    implications: str
    options: list[AskOption]
    default: str | None
    asker: Asker
    answer: AskAnswer | None
    delivery: Delivery | None
    delivery_error: str | None


class NewDecided(_Request):
    what: str
    alternative: str | None = None
    decided_by: str
    decider: Asker

    @model_validator(mode="after")
    def _is_well_formed(self) -> Self:
        _require_one_line(self.what, "what")
        _require_text(self.decided_by, "decidedBy")
        return self


class OverruleRequest(_Request):
    id: str
    correction: str
    decider: Asker

    @model_validator(mode="after")
    def _has_correction(self) -> Self:
        _require_text(self.correction, "correction")
        return self


class Overrule(_Model):
    correction: str
    at: datetime
    delivery: Delivery
    delivery_error: str | None


class DecidedEntry(_Model):
    id: str
    at: datetime
    what: str
    alternative: str | None
    decided_by: str
    decider: Asker
    overrule: Overrule | None


@dataclass(frozen=True)
class DeliveryOutcome:
    delivery: Delivery
    error: str | None = None


ASK_COLUMNS = """
    id, created_at, question, problem, implications, options, default_label, asker_session, asker_wave, asker_task,
    answer_option, answer_text, answered_at, delivery, delivery_error
"""
OVERRULE_COLUMNS = "correction, o.created_at, o.delivery, o.delivery_error"
DECIDED_SELECT = f"""
    SELECT e.id, e.created_at, what, alternative, decided_by, decider_session, decider_wave, decider_task, {OVERRULE_COLUMNS}
    FROM decided_entries e LEFT JOIN decision_overrules o ON o.entry_id = '{RECORDED_PREFIX}' || e.id::text
"""


def _ask(row: tuple[Any, ...]) -> Ask:
    ask_id, at, question, problem, implications, options, default, session, wave, task = row[:10]
    answer_option, answer_text, answered_at, delivery, delivery_error = row[10:]
    answer = None if answer_text is None else AskAnswer(option=answer_option, text=answer_text, at=answered_at)
    return Ask(
        id=str(ask_id),
        at=at,
        question=question,
        problem=problem,
        implications=implications,
        options=[AskOption.model_validate(option) for option in options],
        default=default,
        asker=Asker(session=session, wave=wave, task=task),
        answer=answer,
        delivery=delivery,
        delivery_error=delivery_error,
    )


def _overrule(columns: tuple[Any, ...]) -> Overrule | None:
    correction, at, delivery, delivery_error = columns
    if correction is None:
        return None
    return Overrule(correction=correction, at=at, delivery=delivery, delivery_error=delivery_error)


def _recorded_entry(row: tuple[Any, ...]) -> DecidedEntry:
    entry_id, at, what, alternative, decided_by, session, wave, task = row[:8]
    return DecidedEntry(
        id=f"{RECORDED_PREFIX}{entry_id}",
        at=at,
        what=what,
        alternative=alternative,
        decided_by=decided_by,
        decider=Asker(session=session, wave=wave, task=task),
        overrule=_overrule(row[8:]),
    )


def _uuid(value: str) -> uuid.UUID:
    """*value* as a uuid; one that is none names nothing stored."""
    try:
        return uuid.UUID(value)
    except ValueError as exc:
        raise DecisionNotFound(f"no decision has id {value!r}") from exc


# --- Change notifications ---


def _announce_change(connection: Connection, changed: DecisionList) -> None:
    """Tell every worker that the list changed once *connection*'s transaction commits."""
    connection.execute("SELECT pg_notify(%s, %s)", (DECISIONS_CHANNEL, changed))


@asynccontextmanager
async def decision_changes(pool: ConnectionPool) -> AsyncIterator[AsyncIterator[str]]:
    """Listen on one dedicated connection; yields the `DecisionList` of each announced change, on any worker."""
    async with listen(pool, DECISIONS_CHANNEL) as changed_lists:
        yield changed_lists


# --- Delivery ---


async def _deliver(target: Asker, text: str, summary: str) -> DeliveryOutcome:
    """Send *text* to the target's task, else its wave, else its session's thread, whose user sees the line *summary*."""
    try:
        if target.task is not None:
            await factory_cli.factory_call("tasks.message", {"id": target.task, "text": text})
        elif target.wave is not None:
            await factory_cli.factory_call("waves.message", {"id": target.wave, "text": text})
        else:
            assert target.session is not None
            thread_id = await _thread_of_session(target.session)
            if thread_id is None:
                return DeliveryOutcome("pending")
            await _inject_into_thread(thread_id, text, summary)
    except DELIVERY_FAILURES as exc:
        return DeliveryOutcome("failed", str(exc))
    return DeliveryOutcome("sent")


async def _thread_of_session(session: str) -> str | None:
    """The app's thread with harness session id *session*, else the one with that thread id."""
    threads = await engine.list_sessions()
    by_harness_session = [thread.thread_id for thread in threads if thread.harness_session_id == session]
    by_thread_id = [thread.thread_id for thread in threads if thread.thread_id == session]
    thread_id = next(iter(by_harness_session + by_thread_id), None)
    if thread_id is None:
        return None
    try:
        await asyncio.to_thread(thread_owners.owner_of, get_postgres_pool(), thread_id)
    except thread_owners.ThreadNotOwned:
        return None
    return thread_id


async def _inject_into_thread(thread_id: str, text: str, summary: str) -> None:
    """Give the thread's agent *text* where its next turn belongs; a running turn gets it between its steps."""
    pool = get_postgres_pool()
    async with spare_threads.place_for_turn(pool, thread_id, "work") as place:
        folder_note = await thread_workspaces.folder_note(pool, thread_id, place)
        await engine.inject(thread_id, text if folder_note is None else f"{folder_note.text}\n\n{text}", summary)
        if place is not None and folder_note is not None:
            await thread_workspaces.mark_folder_told(pool, thread_id, place)


# --- Asks ---


def create_ask(request: NewAsk) -> Ask:
    """Store a new open ask."""
    options = Jsonb([option.model_dump() for option in request.options])
    asker = request.asker
    with get_postgres_pool().connection() as connection:
        row = connection.execute(
            f"""
            INSERT INTO decision_asks
                (id, question, problem, implications, options, default_label, asker_session, asker_wave, asker_task)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING {ASK_COLUMNS}
            """,
            (
                uuid.uuid4(),
                request.question,
                request.problem,
                request.implications,
                options,
                request.default,
                asker.session,
                asker.wave,
                asker.task,
            ),
        ).fetchone()
        _announce_change(connection, "asks")
    assert row is not None
    return _ask(row)


def open_asks() -> list[Ask]:
    """The unanswered asks, oldest first."""
    with get_postgres_pool().connection() as connection:
        rows = connection.execute(
            f"SELECT {ASK_COLUMNS} FROM decision_asks WHERE answer_text IS NULL ORDER BY created_at, id"
        ).fetchall()
    return [_ask(row) for row in rows]


def get_ask(ask_id: str) -> Ask:
    """The ask, open or answered."""
    with get_postgres_pool().connection() as connection:
        row = connection.execute(f"SELECT {ASK_COLUMNS} FROM decision_asks WHERE id = %s", (_uuid(ask_id),)).fetchone()
    if row is None:
        raise DecisionNotFound(f"no ask has id {ask_id!r}")
    return _ask(row)


def _store_answer(ask_id: str, answer: AnswerRequest) -> Ask:
    ask = get_ask(ask_id)
    if ask.answer is not None:
        raise DecisionAlreadySettled(f"ask {ask_id} is answered already")
    if answer.option is not None and not 0 <= answer.option < len(ask.options):
        raise InvalidAnswer(f"option {answer.option} is out of range: the ask has {len(ask.options)} options")
    text = ask.options[answer.option].label if answer.option is not None else answer.text
    with get_postgres_pool().connection() as connection:
        row = connection.execute(
            f"""
            UPDATE decision_asks SET answer_option = %s, answer_text = %s, answered_at = now(), delivery = 'pending'
            WHERE id = %s AND answer_text IS NULL
            RETURNING {ASK_COLUMNS}
            """,
            (answer.option, text, ask.id),
        ).fetchone()
        if row is not None:
            _announce_change(connection, "asks")
    if row is None:
        raise DecisionAlreadySettled(f"ask {ask_id} is answered already")
    return _ask(row)


def _store_ask_delivery(ask_id: str, outcome: DeliveryOutcome) -> Ask:
    with get_postgres_pool().connection() as connection:
        row = connection.execute(
            f"UPDATE decision_asks SET delivery = %s, delivery_error = %s WHERE id = %s RETURNING {ASK_COLUMNS}",
            (outcome.delivery, outcome.error, ask_id),
        ).fetchone()
    assert row is not None
    return _ask(row)


async def answer_ask(ask_id: str, answer: AnswerRequest) -> Ask:
    """Store the owner's answer, then deliver it to the asker."""
    ask = await asyncio.to_thread(_store_answer, ask_id, answer)
    assert ask.answer is not None
    text = f"Decision {ask.id} answered: {ask.question} -> {ask.answer.text}"
    outcome = await _deliver(ask.asker, text, f"You answered: {ask.question}")
    return await asyncio.to_thread(_store_ask_delivery, ask.id, outcome)


# --- Decided for you ---


def record_decision(request: NewDecided) -> DecidedEntry:
    """Store a decision an agent took for the owner."""
    decider = request.decider
    with get_postgres_pool().connection() as connection:
        row = connection.execute(
            """
            INSERT INTO decided_entries
                (id, what, alternative, decided_by, decider_session, decider_wave, decider_task)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            RETURNING id, created_at, what, alternative, decided_by, decider_session, decider_wave, decider_task
            """,
            (uuid.uuid4(), request.what, request.alternative, request.decided_by, decider.session, decider.wave, decider.task),
        ).fetchone()
        _announce_change(connection, "decided")
    assert row is not None
    return _recorded_entry((*row, None, None, None, None))


def _recorded_entries() -> list[DecidedEntry]:
    with get_postgres_pool().connection() as connection:
        rows = connection.execute(DECIDED_SELECT).fetchall()
    return [_recorded_entry(row) for row in rows]


def _recorded(entry_id: str) -> DecidedEntry:
    record_id = _uuid(entry_id.removeprefix(RECORDED_PREFIX))
    with get_postgres_pool().connection() as connection:
        row = connection.execute(f"{DECIDED_SELECT} WHERE e.id = %s", (record_id,)).fetchone()
    if row is None:
        raise DecisionNotFound(f"no decided entry has id {entry_id!r}")
    return _recorded_entry(row)


def _stored_overrules(entry_ids: list[str]) -> dict[str, Overrule]:
    with get_postgres_pool().connection() as connection:
        rows = connection.execute(
            f"SELECT entry_id, {OVERRULE_COLUMNS} FROM decision_overrules o WHERE entry_id = ANY(%s::text[])",
            (entry_ids,),
        ).fetchall()
    return {row[0]: overrule for row in rows if (overrule := _overrule(row[1:])) is not None}


def _first_line(text: str) -> str | None:
    return next((line.strip() for line in text.splitlines() if line.strip()), None)


def _factory_entry(decision: ListedDecision, origin: str) -> DecidedEntry:
    """A `decisions.list` entry as a decided entry, without its overrule.

    - `{at, onBehalf: {what, alternative}}` (the supervisor's `decisions.record`): its what and alternative as given
    - `{at, card}` (a notice it settled): what `<title>: <first line of text>`, no alternative
    - id `factory:<card.answers>`, else `factory:<at>`
    """
    card, on_behalf = decision.card, decision.on_behalf
    key = (card and card.answers) or decision.at
    if on_behalf is not None:
        what, alternative = on_behalf.what, on_behalf.alternative
    elif card is not None:
        line = _first_line(card.text or "")
        what, alternative = card.title if line is None else f"{card.title}: {line}", None
    else:
        raise UpstreamContractError("The factory answered a decision with neither a card nor onBehalf")
    return DecidedEntry(
        id=f"{FACTORY_PREFIX}{key}",
        at=datetime.fromisoformat(decision.at),
        what=what,
        alternative=alternative,
        decided_by=FACTORY_DECIDED_BY,
        decider=Asker(session=origin),
        overrule=None,
    )


async def _factory_entries(origin: str) -> list[DecidedEntry]:
    """The factory's decisions of session *origin*, each with its stored overrule."""
    answer = await factory_cli.factory_call("decisions.list", {"origin": origin})
    listed = factory_cli.validated(ListedDecisions, answer)
    entries = [_factory_entry(decision, origin) for decision in listed.decisions]
    overrules = await asyncio.to_thread(_stored_overrules, [entry.id for entry in entries])
    return [entry.model_copy(update={"overrule": overrules.get(entry.id)}) for entry in entries]


def _sort_time(entry: DecidedEntry) -> datetime:
    """The entry's time, comparable across stored (aware) and factory (ISO, maybe without offset) times."""
    return entry.at if entry.at.tzinfo is not None else entry.at.replace(tzinfo=UTC)


async def decided_entries(origin: str | None = None) -> list[DecidedEntry]:
    """Every recorded entry, plus the factory's decisions of session *origin* when given; newest first."""
    entries = await asyncio.to_thread(_recorded_entries)
    if origin is not None:
        entries += await _factory_entries(origin)
    return sorted(entries, key=_sort_time, reverse=True)


async def _overruled_entry(request: OverruleRequest) -> DecidedEntry:
    """The entry *request* overrules: stored for `recorded:`, looked up in the decider's `decisions.list` for `factory:`."""
    if request.id.startswith(RECORDED_PREFIX):
        return await asyncio.to_thread(_recorded, request.id)
    if request.id.startswith(FACTORY_PREFIX) and request.decider.session is not None:
        for entry in await _factory_entries(request.decider.session):
            if entry.id == request.id:
                return entry
    raise DecisionNotFound(f"no decided entry has id {request.id!r}")


def _store_overrule(entry_id: str, correction: str) -> None:
    with get_postgres_pool().connection() as connection:
        inserted = connection.execute(
            """
            INSERT INTO decision_overrules (entry_id, correction, delivery) VALUES (%s, %s, 'pending')
            ON CONFLICT (entry_id) DO NOTHING
            """,
            (entry_id, correction),
        ).rowcount
        if inserted:
            _announce_change(connection, "decided")
    if not inserted:
        raise DecisionAlreadySettled(f"entry {entry_id} is overruled already")


def _store_overrule_delivery(entry_id: str, outcome: DeliveryOutcome) -> Overrule:
    with get_postgres_pool().connection() as connection:
        row = connection.execute(
            f"""
            UPDATE decision_overrules o SET delivery = %s, delivery_error = %s WHERE entry_id = %s
            RETURNING {OVERRULE_COLUMNS}
            """,
            (outcome.delivery, outcome.error, entry_id),
        ).fetchone()
        _announce_change(connection, "decided")
    assert row is not None
    overrule = _overrule(row)
    assert overrule is not None
    return overrule


async def overrule(request: OverruleRequest) -> DecidedEntry:
    """Store the owner's correction of an entry, then deliver it to the decider."""
    entry = await _overruled_entry(request)
    if entry.overrule is not None:
        raise DecisionAlreadySettled(f"entry {entry.id} is overruled already")
    await asyncio.to_thread(_store_overrule, entry.id, request.correction)
    text = f'The owner overrules your decision "{entry.what}": {request.correction}'
    outcome = await _deliver(entry.decider, text, f"You overruled: {entry.what}")
    stored = await asyncio.to_thread(_store_overrule_delivery, entry.id, outcome)
    return entry.model_copy(update={"overrule": stored})
