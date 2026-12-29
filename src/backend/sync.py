"""Fan PostgreSQL change notifications out to per-user subscribers, and the listening every such fan-out shares.

A subscriber that could miss a change is closed: its stream ends, and its client resumes from the last change it saw.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from contextlib import asynccontextmanager, suppress
import json
import logging
from typing import TYPE_CHECKING, AsyncIterator, override

from lib.foundation import background
from lib.storage.changes import CHANNEL
from lib.storage.postgres_pool import listen

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractAsyncContextManager
    from uuid import UUID

    from psycopg_pool import ConnectionPool

# Enough to absorb a bulk import.
QUEUE_MAXSIZE = 256

RETRY_SECONDS = 1

logger = logging.getLogger(__name__)
_failures = background.FailureLog(logger, "Listening for %s failed; retrying: %s")

# None ends the subscriber's stream.
_Queue = asyncio.Queue["dict | None"]


def _close_queue(queue: _Queue) -> None:
    """End the subscriber's stream and discard what it has not read, so its client cannot resume past a missed change."""
    while not queue.empty():
        queue.get_nowait()
    queue.put_nowait(None)


class BackgroundWatch(ABC):
    """Follows a source in the background from `start` to `stop`; a new start may come while the last run still ends."""

    _task: asyncio.Task[None] | None = None

    async def start(self, pool: ConnectionPool) -> None:
        """Follow the source unless already doing so; returns once the watch is ready."""
        if self._task is not None:
            return
        is_ready = asyncio.Event()
        self._task = asyncio.create_task(self._watch_forever(pool, is_ready))
        await is_ready.wait()

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    @abstractmethod
    async def _watch_forever(self, pool: ConnectionPool, is_ready: asyncio.Event) -> None:
        """Follow the source until cancelled, and set *is_ready* once `start` may return."""


class ChangeListener[Payload](BackgroundWatch):
    """Listens for one kind of database change, reconnecting when that fails; ready once its first attempt is over."""

    def __init__(
        self, subject: str, changes: Callable[[ConnectionPool], AbstractAsyncContextManager[AsyncIterator[Payload]]]
    ) -> None:
        self._subject = subject
        self._changes = changes

    @abstractmethod
    async def _handle(self, pool: ConnectionPool, payload: Payload) -> None:
        """Pass one change on."""

    @abstractmethod
    def _disconnect_consumers(self) -> None:
        """End every consumer's connection, so that it reads again what it may have missed."""

    async def _watch_forever(self, pool: ConnectionPool, is_ready: asyncio.Event) -> None:
        has_missed_changes = False
        while True:
            try:
                async with self._changes(pool) as payloads:
                    _failures.succeeded(self._subject)
                    if has_missed_changes:
                        # Postgres repeats nothing. Only now: who resumed before the LISTEN could miss a change again
                        self._disconnect_consumers()
                    is_ready.set()
                    async for payload in payloads:
                        await self._handle(pool, payload)
            except Exception as error:
                _failures.failed(self._subject, f"{type(error).__name__}: {error}")
            has_missed_changes = True
            is_ready.set()
            await asyncio.sleep(RETRY_SECONDS)


class ChangeBroker(ChangeListener[str]):
    """Listens for committed changes and hands each to the subscribers of its user."""

    def __init__(self) -> None:
        super().__init__("changes", lambda pool: listen(pool, CHANNEL))
        self._subscribers: dict[str, set[_Queue]] = {}

    async def stop(self) -> None:
        """Stop listening, if started, and close every subscriber."""
        await super().stop()
        self._disconnect_consumers()

    @override
    async def _handle(self, pool: ConnectionPool, payload: str) -> None:
        self.dispatch(payload)

    def _disconnect_consumers(self) -> None:
        for queues in self._subscribers.values():
            for queue in queues:
                _close_queue(queue)
        self._subscribers.clear()

    @asynccontextmanager
    async def subscribe(self, user_id: UUID) -> AsyncIterator[AsyncIterator[dict]]:
        """Yield this user's changes as they are committed, from now on."""
        queue: _Queue = asyncio.Queue(maxsize=QUEUE_MAXSIZE)
        key = str(user_id)
        self._subscribers.setdefault(key, set()).add(queue)
        try:
            yield self._drain(queue)
        finally:
            queues = self._subscribers.get(key)
            if queues is not None:
                queues.discard(queue)
                if not queues:
                    del self._subscribers[key]

    def dispatch(self, payload: str) -> None:
        """Hand the change in *payload* to its user's subscribers; one that has fallen too far behind is closed."""
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            logger.warning("Ignoring malformed change notification")
            return
        queues = self._subscribers.get(str(event.get("user_id")))
        if not queues:
            return
        for queue in list(queues):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                logger.warning("Dropping change subscriber that fell %d events behind", QUEUE_MAXSIZE)
                queues.discard(queue)
                _close_queue(queue)

    async def _drain(self, queue: _Queue) -> AsyncIterator[dict]:
        while True:
            event = await queue.get()
            if event is None:
                return
            yield event


_broker = ChangeBroker()


def get_change_broker() -> ChangeBroker:
    """The broker all streams of this process share."""
    return _broker
