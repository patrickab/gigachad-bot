"""Decisions the factory's supervisors took for the owner, the same for every user.

A correction is stored first, then delivered to the agent as the owner wrote it. One whose delivery fails stays
stored as `failed`; one for a session that is no thread of the app stays `pending` and is not sent later.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Self

from psycopg import Connection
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
    from contextlib import AbstractAsyncContextManager

Delivery = Literal["sent", "pending", "failed"]

DECISIONS_CHANNEL = "decisions_changed"

FACTORY_PREFIX = "factory:"
FACTORY_DECIDED_BY = "supervisor"
DELIVERY_FAILURES = (
    factory_cli.FactoryCallError,
    factory_cli.FactoryCliMissing,
    UpstreamUnavailable,
    UpstreamContractError,
    UpstreamRequestFailed,
    engine.ThreadNotFound,
    thread_workspaces.WorkspaceEnded,
    PreviewError,
)


class DecisionNotFound(LookupError):
    pass


class DecisionAlreadySettled(RuntimeError):
    """The entry is overruled already, which happens at most once."""


class _Model(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, frozen=True)


class _Request(_Model):
    model_config = ConfigDict(extra="forbid")


def _require_text(value: str, name: str) -> None:
    if not value.strip():
        raise ValueError(f"{name} must not be empty")


class OverruleRequest(_Request):
    id: str
    correction: str
    session: str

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
    session: str
    overrule: Overrule | None


@dataclass(frozen=True)
class DeliveryOutcome:
    delivery: Delivery
    error: str | None = None


OVERRULE_COLUMNS = "correction, created_at, delivery, delivery_error"


def _overrule(columns: tuple[Any, ...]) -> Overrule:
    correction, at, delivery, delivery_error = columns
    return Overrule(correction=correction, at=at, delivery=delivery, delivery_error=delivery_error)


def _announce_change(connection: Connection) -> None:
    """Announce to every backend worker that the decided list changed, once *connection*'s transaction commits."""
    connection.execute("SELECT pg_notify(%s, '')", (DECISIONS_CHANNEL,))


def decision_changes(pool: ConnectionPool) -> AbstractAsyncContextManager[AsyncIterator[str]]:
    """One item per change of the decided list from now on, on any backend worker."""
    return listen(pool, DECISIONS_CHANNEL)


async def _deliver(session: str, text: str, summary: str) -> DeliveryOutcome:
    """Send *text* to the thread of *session*, which shows the user *summary*."""
    try:
        thread_id = await _thread_of_session(session)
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
    # The engine also lists sessions that are no threads of the app, such as one open in a terminal.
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


def _stored_overrules(entry_ids: list[str]) -> dict[str, Overrule]:
    with get_postgres_pool().connection() as connection:
        rows = connection.execute(
            f"SELECT entry_id, {OVERRULE_COLUMNS} FROM decision_overrules WHERE entry_id = ANY(%s::text[])",
            (entry_ids,),
        ).fetchall()
    return {row[0]: _overrule(row[1:]) for row in rows}


def _first_line(text: str) -> str | None:
    return next((line.strip() for line in text.splitlines() if line.strip()), None)


def _factory_entry(decision: ListedDecision, origin: str) -> DecidedEntry:
    """A decision of the factory's `decisions.list` as an entry, without its overrule.

    decision : ListedDecision
        `{at, onBehalf: {what, alternative}}` -> recorded by the supervisor for the owner
        `{at, card}` -> a notice the supervisor settled, told by the card's title and first line of text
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
        session=origin,
        overrule=None,
    )


def _sort_time(entry: DecidedEntry) -> datetime:
    # The factory's times may lack an offset.
    return entry.at if entry.at.tzinfo is not None else entry.at.replace(tzinfo=UTC)


async def decided_entries(origin: str) -> list[DecidedEntry]:
    """The factory's decisions of session *origin*, each with its stored overrule; newest first."""
    answer = await factory_cli.factory_call("decisions.list", {"origin": origin})
    listed = factory_cli.validated(ListedDecisions, answer)
    entries = [_factory_entry(decision, origin) for decision in listed.decisions]
    overrules = await asyncio.to_thread(_stored_overrules, [entry.id for entry in entries])
    overruled = [entry.model_copy(update={"overrule": overrules.get(entry.id)}) for entry in entries]
    return sorted(overruled, key=_sort_time, reverse=True)


async def _overruled_entry(request: OverruleRequest) -> DecidedEntry:
    for entry in await decided_entries(request.session):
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
            _announce_change(connection)
    if not inserted:
        raise DecisionAlreadySettled(f"entry {entry_id} is overruled already")


def _store_overrule_delivery(entry_id: str, outcome: DeliveryOutcome) -> Overrule:
    with get_postgres_pool().connection() as connection:
        row = connection.execute(
            f"""
            UPDATE decision_overrules SET delivery = %s, delivery_error = %s WHERE entry_id = %s
            RETURNING {OVERRULE_COLUMNS}
            """,
            (outcome.delivery, outcome.error, entry_id),
        ).fetchone()
        _announce_change(connection)
    assert row is not None
    return _overrule(row)


async def overrule(request: OverruleRequest) -> DecidedEntry:
    """Store the owner's correction of an entry, then deliver it to the session that decided."""
    entry = await _overruled_entry(request)
    if entry.overrule is not None:
        raise DecisionAlreadySettled(f"entry {entry.id} is overruled already")
    await asyncio.to_thread(_store_overrule, entry.id, request.correction)
    text = f'The owner overrules your decision "{entry.what}": {request.correction}'
    outcome = await _deliver(entry.session, text, f"You overruled: {entry.what}")
    stored = await asyncio.to_thread(_store_overrule_delivery, entry.id, outcome)
    return entry.model_copy(update={"overrule": stored})
