"""Secrets an agent thread asks the user for: the request store and the resolution of the user's answer.

- The user answers a request with a reference (`bw://<item>/<field>`, `op://<vault>/<item>/<field>`): `resolve`
  fetches the value from the Bitwarden (`bw`) or 1Password (`op`) CLI at the moment of use
- Or with a literal value: the route hands it to genai-host, which holds it in memory; the row only records
  `answered_by_value`, and `resolve` of such a handle is `SecretHandleUnusable` (only genai-host can answer it)
- A value is never stored, logged or returned anywhere but to `resolve`'s caller; answering fetches it once and
  discards it, so a reference that does not resolve is refused at once
- `request` opens a request and waits for it (genai-host's `request_secret` tool, `backend.routes.tool_server`); one
  still open at its timeout is declined, so its card disappears
- The CLIs run with this process's environment: `bw` needs `BW_SESSION` (an unlocked vault), `op` a signed-in session
  (`OP_SERVICE_ACCOUNT_TOKEN` or `OP_SESSION_<account>`). They never prompt and are killed after a timeout, so a
  locked or signed-out CLI is a `SecretUnresolvable`, never a hang
- The only reader and writer of `thread_secret_requests`; rows go with their thread (`agent_threads`, `lib.threads.thread_owners`)
- Production runs several backend workers: every change of a thread's open requests is a Postgres NOTIFY on
  `CHANNEL` (payload: the thread id), which `changes()` listens to; `backend.thread_feed` relays it to sockets
"""

from __future__ import annotations

import asyncio
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import dataclass
import json
import re
import subprocess
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

import psycopg

from lib.threads.thread_owners import ThreadNotOwned

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from datetime import datetime

    from psycopg_pool import ConnectionPool

CHANNEL = "thread_secrets"
CLI_TIMEOUT_SECONDS = 30
MAX_REQUEST_TIMEOUT_SECONDS = 3600
BITWARDEN_REFERENCE = re.compile(r"bw://(?P<item>[^/]+)/(?P<field>[^/]+)")
ONE_PASSWORD_REFERENCE = re.compile(r"op://[^/]+/[^/]+/[^/]+")
# Fields of a Bitwarden item's login; any other field name is looked up among the item's custom fields.
BITWARDEN_LOGIN_FIELDS = ("username", "password")

RequestState = Literal["open", "answered", "declined"]
SettledState = Literal["answered", "declined"]
OutcomeState = Literal["answered", "declined", "timedOut"]


class SecretRequestNotFound(LookupError):
    """No such request for the thread, or it is not in the state the operation needs."""


class SecretHandleUnusable(SecretRequestNotFound):
    """The thread's request holds no reference to fetch: still open, declined, or answered with a value."""


class SecretReferenceRefused(ValueError):
    """A reference that cannot be used: malformed, of another scheme, or not resolvable now."""


class SecretUnresolvable(SecretReferenceRefused):
    """The CLI could not fetch the reference's value (locked, signed out, missing item or field, not installed)."""


@dataclass(frozen=True)
class SecretRequest:
    request_id: str
    name: str
    purpose: str
    created_at: datetime


@dataclass(frozen=True)
class SecretRequestOutcome:
    """How a request opened by `ThreadSecrets.request` ended; `request_id` is the handle once answered."""

    request_id: str
    state: OutcomeState


class ThreadSecrets:
    """The secret requests of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`)."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def open(self, thread_id: str, name: str, purpose: str) -> str:
        """Open a request for the thread and return its id, the handle `resolve` takes once it is answered."""
        request_id = str(uuid4())
        try:
            with self._pool.connection() as connection, connection.transaction():
                connection.execute(
                    "INSERT INTO thread_secret_requests (request_id, thread_id, name, purpose) VALUES (%s, %s, %s, %s)",
                    (request_id, thread_id, name, purpose),
                )
                _notify(connection, thread_id)
        except psycopg.errors.ForeignKeyViolation as exc:
            raise ThreadNotOwned(thread_id) from exc
        return request_id

    def open_requests(self, thread_id: str) -> list[SecretRequest]:
        """The thread's open requests, oldest first."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT request_id, name, purpose, created_at FROM thread_secret_requests"
                " WHERE thread_id = %s AND state = 'open' ORDER BY created_at",
                (thread_id,),
            ).fetchall()
        return [SecretRequest(*row) for row in rows]

    def threads_with_open_requests(self, thread_ids: list[str]) -> set[str]:
        """Those of *thread_ids* that wait for a secret; a request older than any wait is a dead one nobody waits for."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT DISTINCT thread_id FROM thread_secret_requests WHERE thread_id = ANY(%s) AND state = 'open'"
                " AND created_at > clock_timestamp() - make_interval(secs => %s)",
                (thread_ids, MAX_REQUEST_TIMEOUT_SECONDS),
            ).fetchall()
        return {thread_id for (thread_id,) in rows}

    def answer(self, thread_id: str, request_id: str, reference: str) -> None:
        """Settle an open request with a reference that resolves now; a refused reference leaves it open."""
        self.require_open(thread_id, request_id)
        fetch_reference(reference)
        self._settle(thread_id, request_id, "answered", reference)

    def answer_by_value(self, thread_id: str, request_id: str) -> None:
        """Settle an open request as answered with a value genai-host already holds; the value never comes here."""
        self._settle(thread_id, request_id, "answered", None, is_by_value=True)

    def decline(self, thread_id: str, request_id: str) -> None:
        self._settle(thread_id, request_id, "declined", None)

    def decline_open(self, thread_id: str) -> None:
        """Decline whatever the thread still asks for: its turn was stopped, so nobody waits for an answer."""
        for request in self.open_requests(thread_id):
            with suppress(SecretRequestNotFound):  # settled meanwhile
                self.decline(thread_id, request.request_id)

    async def request(self, thread_id: str, name: str, purpose: str, timeout_seconds: float) -> SecretRequestOutcome:
        """Open a request and wait until it settles; one still open after *timeout_seconds* is declined."""
        request_id = await asyncio.to_thread(self.open, thread_id, name, purpose)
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
        """The value behind the thread's request *handle* answered with a reference, fetched now.

        - `SecretRequestNotFound`: no such request of this thread
        - `SecretHandleUnusable`: open, declined, or answered with a value (held by genai-host only)
        - `SecretUnresolvable`: the CLI cannot fetch the reference now
        """
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT state, reference FROM thread_secret_requests WHERE request_id = %s AND thread_id = %s",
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
            # Read only once listening, so a settlement between the read and the LISTEN is not missed.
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

    @asynccontextmanager
    async def changes(self) -> AsyncIterator[AsyncIterator[str]]:
        """Listen on one dedicated connection; yields the ids of threads whose open requests change, on any worker."""
        async with await psycopg.AsyncConnection.connect(self._pool.conninfo, autocommit=True) as connection:
            await connection.execute(f"LISTEN {CHANNEL}")
            # Closed before the connection: a suspended `notifies()` holds the connection's lock, so closing the
            # connection first (a caller returning mid-iteration, like `wait`) would hang until cancelled.
            async with aclosing(connection.notifies()) as notifications:
                yield (notification.payload async for notification in notifications)

    def _state(self, request_id: str) -> tuple[str, RequestState]:
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT thread_id, state FROM thread_secret_requests WHERE request_id = %s", (request_id,)
            ).fetchone()
        if row is None:
            raise SecretRequestNotFound(f"No secret request {request_id}")
        return row[0], row[1]

    def require_open(self, thread_id: str, request_id: str) -> None:
        """`SecretRequestNotFound` unless the request is the thread's and still open."""
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM thread_secret_requests WHERE request_id = %s AND thread_id = %s AND state = 'open'",
                (request_id, thread_id),
            ).fetchone()
        if row is None:
            raise SecretRequestNotFound(f"No open secret request {request_id} for thread {thread_id}")

    def _settle(
        self, thread_id: str, request_id: str, state: SettledState, reference: str | None, *, is_by_value: bool = False
    ) -> None:
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                "UPDATE thread_secret_requests"
                " SET state = %s, reference = %s, answered_by_value = %s, settled_at = clock_timestamp()"
                " WHERE request_id = %s AND thread_id = %s AND state = 'open' RETURNING 1",
                (state, reference, is_by_value, request_id, thread_id),
            ).fetchone()
            if row is None:
                raise SecretRequestNotFound(f"No open secret request {request_id} for thread {thread_id}")
            _notify(connection, thread_id)


def _notify(connection: psycopg.Connection, thread_id: str) -> None:
    """Announce a change of the thread's open requests to every worker once the transaction commits."""
    connection.execute("SELECT pg_notify(%s, %s)", (CHANNEL, thread_id))


def fetch_reference(reference: str) -> str:
    """The value behind a `bw://` or `op://` reference, fetched from its CLI now."""
    if bitwarden := BITWARDEN_REFERENCE.fullmatch(reference):
        return _fetch_bitwarden(bitwarden["item"], bitwarden["field"])
    if ONE_PASSWORD_REFERENCE.fullmatch(reference):
        return _run_cli(["op", "read", "--no-newline", reference])
    raise SecretReferenceRefused("Expected a reference bw://<item>/<field> or op://<vault>/<item>/<field>")


def _fetch_bitwarden(item_name: str, field: str) -> str:
    try:
        item = json.loads(_run_cli(["bw", "get", "item", item_name, "--nointeraction"]))
    except json.JSONDecodeError:
        # `from None`: the output may hold the item's secrets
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


def _run_cli(command: list[str]) -> str:
    """The CLI's standard output; its error output becomes the refusal's message (it never holds the value)."""
    program = command[0]
    try:
        completed = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=CLI_TIMEOUT_SECONDS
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
