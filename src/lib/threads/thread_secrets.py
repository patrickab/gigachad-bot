"""Secrets an agent thread asks the user for, answered with a reference into Bitwarden or 1Password or with a value.

No value is ever stored or logged here: a reference is fetched at each use, a literal value is held by genai-host.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime  # noqa: TC003 - Pydantic resolves it at runtime
import json
import re
import subprocess
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

import psycopg

from lib.foundation.upstream import ContractModel
from lib.storage.postgres_pool import listen
from lib.threads.thread_owners import ThreadNotOwned

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager

    from psycopg_pool import ConnectionPool

CHANNEL = "thread_secrets"
CLI_TIMEOUT_SECONDS = 30
MAX_REQUEST_TIMEOUT_SECONDS = 3600
# Beyond the longest wait, so that a request is never taken from a waiter about to time out.
ABANDONED_AFTER_SECONDS = MAX_REQUEST_TIMEOUT_SECONDS + 60
BITWARDEN_REFERENCE = re.compile(r"bw://(?P<item>[^/]+)/(?P<field>[^/]+)")
ONE_PASSWORD_REFERENCE = re.compile(r"op://[^/]+/[^/]+/[^/]+")
BITWARDEN_LOGIN_FIELDS = ("username", "password")

RequestState = Literal["open", "answered", "declined"]
SettledState = Literal["answered", "declined"]
OutcomeState = Literal["answered", "declined", "timedOut"]
RequestKind = Literal["secret", "use_passkey", "create_passkey"]


class SecretRequestNotFound(LookupError):
    """The thread has no such request, or it is not in the state the operation needs."""


class SecretHandleUnusable(SecretRequestNotFound):
    """The request holds no reference to fetch: still open, declined, or answered with a value."""


class SecretReferenceRefused(ValueError):
    """A reference that cannot be used: malformed, of another scheme, or not resolvable now."""


class SecretUnresolvable(SecretReferenceRefused):
    """The CLI could not fetch the reference's value (locked, signed out, missing item or field, not installed)."""


@dataclass(frozen=True)
class SecretRequest:
    """An open request as the browser gets it: never give it the reference or the value."""

    __pydantic_config__ = ContractModel.model_config

    request_id: str
    name: str
    purpose: str
    created_at: datetime
    kind: RequestKind = "secret"
    """For a passkey `name` is the host of the page that asks."""


@dataclass(frozen=True)
class SecretRequestOutcome:
    request_id: str
    state: OutcomeState


@dataclass(frozen=True)
class Approval:
    kind: RequestKind
    name: str
    reference: str | None
    is_always_allowed: bool


class ThreadSecrets:
    """The secret requests of every thread; whether the user owns the thread is for the caller to check."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def open(self, thread_id: str, name: str, purpose: str, kind: RequestKind = "secret") -> str:
        """Open a request and return its id, the handle `resolve` takes once it is answered."""
        request_id = str(uuid4())
        try:
            with self._pool.connection() as connection, connection.transaction():
                connection.execute(
                    "INSERT INTO thread_secret_requests (request_id, thread_id, name, purpose, kind) VALUES (%s, %s, %s, %s, %s)",
                    (request_id, thread_id, name, purpose, kind),
                )
                _notify(connection, thread_id)
        except psycopg.errors.ForeignKeyViolation as exc:
            raise ThreadNotOwned(thread_id) from exc
        return request_id

    def open_requests(self, thread_id: str) -> list[SecretRequest]:
        """The requests that still wait for the user, oldest first; those nobody waits for any more are declined."""
        with self._pool.connection() as connection:
            _decline_abandoned(connection, [thread_id])
            rows = connection.execute(
                "SELECT request_id, name, purpose, created_at, kind FROM thread_secret_requests"
                " WHERE thread_id = %s AND state = 'open' ORDER BY created_at",
                (thread_id,),
            ).fetchall()
        return [SecretRequest(*row) for row in rows]

    def threads_with_open_requests(self, thread_ids: list[str]) -> set[str]:
        """Those of *thread_ids* with an open request; declines their abandoned requests."""
        with self._pool.connection() as connection:
            _decline_abandoned(connection, thread_ids)
            rows = connection.execute(
                "SELECT DISTINCT thread_id FROM thread_secret_requests WHERE thread_id = ANY(%s) AND state = 'open'",
                (thread_ids,),
            ).fetchall()
        return {thread_id for (thread_id,) in rows}

    def answer(self, thread_id: str, request_id: str, reference: str) -> None:
        """Settle an open request with a reference that resolves now; a refused reference leaves it open."""
        self.require_open(thread_id, request_id, "secret")
        fetch_reference(reference)
        self._settle(thread_id, request_id, "answered", reference)

    def answer_by_value(self, thread_id: str, request_id: str) -> None:
        """Settle an open request as answered with a value genai-host already holds."""
        self._settle(thread_id, request_id, "answered", None, is_by_value=True)

    def approve(self, thread_id: str, request_id: str, reference: str, *, is_always_allowed: bool) -> None:
        """Settle an open passkey request; *reference* is the passkey's, or the vault a new one goes to."""
        self._settle(thread_id, request_id, "answered", reference, is_always_allowed=is_always_allowed)

    def approval(self, thread_id: str, request_id: str) -> Approval:
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT kind, name, reference, is_always_allowed FROM thread_secret_requests"
                " WHERE request_id = %s AND thread_id = %s",
                (request_id, thread_id),
            ).fetchone()
        if row is None:
            raise SecretRequestNotFound(f"No secret request {request_id} for thread {thread_id}")
        return Approval(*row)

    def decline(self, thread_id: str, request_id: str) -> None:
        self._settle(thread_id, request_id, "declined", None)

    def decline_open(self, thread_id: str) -> None:
        for request in self.open_requests(thread_id):
            with suppress(SecretRequestNotFound):  # settled meanwhile
                self.decline(thread_id, request.request_id)

    async def request(
        self, thread_id: str, name: str, purpose: str, timeout_seconds: float, kind: RequestKind = "secret"
    ) -> SecretRequestOutcome:
        """Open a request and wait until it settles; one still open after *timeout_seconds* is declined."""
        request_id = await asyncio.to_thread(self.open, thread_id, name, purpose, kind)
        try:
            state: OutcomeState = await self.wait(request_id, timeout_seconds)
        except TimeoutError:
            try:
                await asyncio.to_thread(self.decline, thread_id, request_id)
                state = "timedOut"
            except SecretRequestNotFound:  # settled between the timeout and the decline
                _, settled_state = await asyncio.to_thread(self._state, request_id)
                state = "answered" if settled_state == "answered" else "declined"
        return SecretRequestOutcome(request_id, state)

    def resolve(self, thread_id: str, handle: str) -> str:
        """The value behind the reference that answered the thread's request *handle*, fetched now."""
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT state, reference FROM thread_secret_requests"
                " WHERE request_id = %s AND thread_id = %s AND kind = 'secret'",
                (handle, thread_id),
            ).fetchone()
        if row is None:
            raise SecretRequestNotFound(f"No secret request {handle} for thread {thread_id}")
        state, reference = row
        if reference is None:
            reason = "answered with a value" if state == "answered" else state
            raise SecretHandleUnusable(f"Secret request {handle} holds no reference to resolve: {reason}")
        return fetch_reference(reference)

    async def wait(self, request_id: str, timeout_seconds: float) -> SettledState:
        """Wait until the request is answered or declined; raise `TimeoutError` when it is still open by then."""
        async with asyncio.timeout(timeout_seconds), self.changes() as changed_thread_ids:
            # Read only once listening, so that no settlement in between is missed.
            thread_id, state = await asyncio.to_thread(self._state, request_id)
            if state != "open":
                return state
            async for changed_thread_id in changed_thread_ids:
                if changed_thread_id != thread_id:
                    continue
                _, state = await asyncio.to_thread(self._state, request_id)
                if state != "open":
                    return state
        raise SecretRequestNotFound(f"Stopped listening before secret request {request_id} settled")

    def changes(self) -> AbstractAsyncContextManager[AsyncIterator[str]]:
        """The ids of threads whose open requests change from now on, on any backend worker."""
        return listen(self._pool, CHANNEL)

    def _state(self, request_id: str) -> tuple[str, RequestState]:
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT thread_id, state FROM thread_secret_requests WHERE request_id = %s", (request_id,)
            ).fetchone()
        if row is None:
            raise SecretRequestNotFound(f"No secret request {request_id}")
        return row[0], row[1]

    def require_open(self, thread_id: str, request_id: str, kind: RequestKind | None = None) -> None:
        """Raise `SecretRequestNotFound` unless the request is among the thread's open ones, of *kind* if given."""
        with self._pool.connection() as connection:
            _decline_abandoned(connection, [thread_id])
            row = connection.execute(
                "SELECT 1 FROM thread_secret_requests WHERE request_id = %s AND thread_id = %s AND state = 'open'"
                " AND kind = coalesce(%s, kind)",
                (request_id, thread_id, kind),
            ).fetchone()
        if row is None:
            raise SecretRequestNotFound(f"No open secret request {request_id} for thread {thread_id}")

    def _settle(
        self,
        thread_id: str,
        request_id: str,
        state: SettledState,
        reference: str | None,
        *,
        is_by_value: bool = False,
        is_always_allowed: bool = False,
    ) -> None:
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                "UPDATE thread_secret_requests"
                " SET state = %s, reference = %s, answered_by_value = %s, is_always_allowed = %s,"
                " settled_at = clock_timestamp()"
                " WHERE request_id = %s AND thread_id = %s AND state = 'open' RETURNING 1",
                (state, reference, is_by_value, is_always_allowed, request_id, thread_id),
            ).fetchone()
            if row is None:
                raise SecretRequestNotFound(f"No open secret request {request_id} for thread {thread_id}")
            _notify(connection, thread_id)


def _decline_abandoned(connection: psycopg.Connection, thread_ids: list[str]) -> None:
    """Decline the requests whose wait ended without settling them, as when their backend worker died."""
    rows = connection.execute(
        "UPDATE thread_secret_requests SET state = 'declined', settled_at = clock_timestamp()"
        " WHERE thread_id = ANY(%s) AND state = 'open' AND created_at < clock_timestamp() - make_interval(secs => %s)"
        " RETURNING thread_id",
        (thread_ids, ABANDONED_AFTER_SECONDS),
    ).fetchall()
    for thread_id in {thread_id for (thread_id,) in rows}:
        _notify(connection, thread_id)


def _notify(connection: psycopg.Connection, thread_id: str) -> None:
    """Announce a change of the thread's open requests once the transaction commits."""
    connection.execute("SELECT pg_notify(%s, %s)", (CHANNEL, thread_id))


def fetch_reference(reference: str) -> str:
    """The value behind `bw://<item>/<field>` or `op://<vault>/<item>/<field>`, fetched from its password manager now."""
    if bitwarden := BITWARDEN_REFERENCE.fullmatch(reference):
        return _fetch_bitwarden(bitwarden["item"], bitwarden["field"])
    if ONE_PASSWORD_REFERENCE.fullmatch(reference):
        return run_cli(["op", "read", "--no-newline", reference])
    raise SecretReferenceRefused("Expected a reference bw://<item>/<field> or op://<vault>/<item>/<field>")


def _fetch_bitwarden(item_name: str, field: str) -> str:
    try:
        item = json.loads(run_cli(["bw", "get", "item", item_name, "--nointeraction"]))
    except json.JSONDecodeError:
        # `from None`: the output may hold the item's secrets.
        raise SecretUnresolvable(f"The bw CLI answered for {item_name!r} with something other than item JSON") from None
    if field in BITWARDEN_LOGIN_FIELDS:
        value = (item.get("login") or {}).get(field)
    elif field == "notes":
        value = item.get("notes")
    else:
        value = next((custom["value"] for custom in item.get("fields") or [] if custom.get("name") == field), None)
    if value is None:
        raise SecretUnresolvable(f"Bitwarden item {item_name!r} has no field {field!r}")
    return value


def run_cli(command: list[str], stdin: str = "") -> str:
    """The CLI's standard output; the first line of its error output is the message of a refusal."""
    program = command[0]
    try:
        completed = subprocess.run(
            command, input=stdin, capture_output=True, text=True, timeout=CLI_TIMEOUT_SECONDS
        )
    except FileNotFoundError as exc:
        raise SecretUnresolvable(f"The {program} CLI is not installed on the server") from exc
    except subprocess.TimeoutExpired:
        # `from None`: the expired call carries the CLI's partial output, which may hold the value.
        raise SecretUnresolvable(
            f"{program} did not answer within {CLI_TIMEOUT_SECONDS} s; is it unlocked and signed in?"
        ) from None
    if completed.returncode != 0:
        reason = completed.stderr.strip().splitlines()[0] if completed.stderr.strip() else f"exit {completed.returncode}"
        raise SecretUnresolvable(f"{program} refused: {reason}")
    return completed.stdout
