"""Fan PostgreSQL change notifications out to per-user subscribers.

A subscriber that could miss a change is closed: its stream ends, and its client resumes from the last change it saw.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import json
import logging
import time
from typing import TYPE_CHECKING, AsyncIterator

from lib.storage.changes import CHANNEL
from lib.storage.postgres_pool import listen

if TYPE_CHECKING:
    from uuid import UUID

    from psycopg_pool import ConnectionPool

# Enough to absorb a bulk import.
QUEUE_MAXSIZE = 256

_BACKOFF_SECONDS = (1, 2, 5, 10, 30)
# A connection that lasted this long resets the backoff.
_HEALTHY_SECONDS = 30

logger = logging.getLogger(__name__)

# None ends the subscriber's stream.
_Queue = asyncio.Queue["dict | None"]


def _close_queue(queue: _Queue) -> None:
    """End the subscriber's stream and discard what it has not read, so its client cannot resume past a missed change."""
    while not queue.empty():
        queue.get_nowait()
    queue.put_nowait(None)


class ChangeBroker:
    """Listens for committed changes and hands each to the subscribers of its user."""

    def __init__(self) -> None:
        self._subscribers: dict[str, set[_Queue]] = {}
        self._task: asyncio.Task[None] | None = None

    async def start(self, pool: ConnectionPool) -> None:
        """Begin listening to the pool's database in the background, unless already running."""
        if self._task is not None:
            return
        self._task = asyncio.create_task(self._listen_forever(pool))

    async def stop(self) -> None:
        """Stop listening, if started, and close every subscriber."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self._close_subscribers()

    def _close_subscribers(self) -> None:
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

    async def _listen_forever(self, pool: ConnectionPool) -> None:
        attempt = 0
        is_reconnect = False
        while True:
            started = time.monotonic()
            try:
                await self._listen_once(pool, is_reconnect=is_reconnect)
            except Exception:
                logger.exception("Change listener failed; reconnecting")
            is_reconnect = True
            attempt = 0 if time.monotonic() - started >= _HEALTHY_SECONDS else min(attempt + 1, len(_BACKOFF_SECONDS) - 1)
            await asyncio.sleep(_BACKOFF_SECONDS[attempt])

    async def _listen_once(self, pool: ConnectionPool, *, is_reconnect: bool) -> None:
        async with listen(pool, CHANNEL) as payloads:
            if is_reconnect:
                # Only now: a client that resumed before the LISTEN could miss a change again.
                self._close_subscribers()
            async for payload in payloads:
                self.dispatch(payload)


_broker = ChangeBroker()


def get_change_broker() -> ChangeBroker:
    """The broker all streams of this process share."""
    return _broker
