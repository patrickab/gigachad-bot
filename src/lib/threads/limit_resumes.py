"""Lets the user's threads go on by themselves after a usage limit stopped them.

- A thread waits when its last turn failed on a rate limit and its provider's login is used up. A mere throttle is no
  wait: a login with room would be sent into the same error again and again
- It goes on once the provider has quota again, by a reset or because another account took over
- A later turn that fails on a limit too takes over the wait. Any other later turn, archiving or deleting the thread
  ends it
- The factory's own agents are no threads of a user: they wait in the factory
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging
import re
from typing import TYPE_CHECKING

from lib.foundation.background import FailureLog, repeat
from lib.model_access import provider_usage
from lib.threads import engine, own_threads, thread_owners, thread_sends
from lib.threads.thread_tool_status import ThreadToolStatus
from lib.threads.thread_workspaces import MergeUnderway, MessageAlreadySent, SessionBusy, WorkspaceEnded

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

CONTINUE_MESSAGE = "Continue where you left off."
POLL_SECONDS = 30
# Threads that stopped together do not all start at once
MAX_RESUMES_PER_PASS = 2
# An older failure is no wait: the user has moved on
MAX_FAILURE_AGE = timedelta(days=1)
# The quota is told up to a minute late, so a login that seems to have room is asked again until then
QUOTA_SETTLES_AFTER = timedelta(minutes=3)

STATUS_SERVER = "gigachad"
STATUS_KEY = "limit-resume"

_LIMIT_FAILURE = re.compile(r"\b429\b|rate[ _-]?limit|usage[ _-]?limit|too many requests", re.IGNORECASE)


@dataclass(frozen=True)
class LimitWait:
    thread_id: str
    turn_id: str
    provider: str


class LimitResumes:
    """Finds the threads a usage limit stopped and sends them on."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool
        # When each failed thread last changed, once it is known whether that failure waits
        self._checked: dict[str, str] = {}
        self._failures = FailureLog(log, "Thread %s does not go on after its usage limit yet: %s")

    async def tick(self) -> None:
        """Note the threads that stopped since, drop the waits that ended and send on those with quota."""
        thread_ids = await asyncio.to_thread(thread_owners.listed_of_everyone, self._pool)
        failed = {thread.thread_id: thread for thread in await engine.list_threads(thread_ids) if _is_resumable(thread)}
        self._checked = {thread_id: at for thread_id, at in self._checked.items() if thread_id in failed}
        waits = {wait.thread_id: wait for wait in await asyncio.to_thread(self._waits)}
        for thread_id in waits.keys() - failed.keys():
            await self._end(waits.pop(thread_id))
        for thread in failed.values():
            try:
                await self._check(thread, waits)
            except Exception as exc:
                self._failures.failed(thread.thread_id, str(exc))
            else:
                self._failures.succeeded(thread.thread_id)
        await self._resume(list(waits.values()))

    async def _check(self, thread: engine.ThreadSummary, waits: dict[str, LimitWait]) -> None:
        """Bring the thread's entry in *waits* in line with its latest failure."""
        wait = waits.get(thread.thread_id)
        age = datetime.now(UTC) - datetime.fromisoformat(thread.updated_at)
        is_outdated = wait is None and age > MAX_FAILURE_AGE
        if is_outdated or self._checked.get(thread.thread_id) == thread.updated_at:
            return
        provider = thread.model.model.partition("/")[0]
        turn_id = await engine.latest_turn(thread.thread_id)
        outcome = await engine.turn_outcome(thread.thread_id, turn_id)
        if outcome is None:  # not told in time: asked again in the next pass
            return
        is_limited = outcome.status == "failed" and _LIMIT_FAILURE.search(outcome.message or "") is not None
        is_noted = wait is not None and wait.turn_id == turn_id
        if is_limited and not is_noted:
            used_up_until = await asyncio.to_thread(_used_up_until, provider)
            # A thread that waits already goes on also when its quota came back before this failure was seen
            if used_up_until or wait is not None:
                waits[thread.thread_id] = LimitWait(thread.thread_id, turn_id, provider)
                await asyncio.to_thread(self._note, waits[thread.thread_id], used_up_until)
            elif age <= QUOTA_SETTLES_AFTER:
                return
        elif not is_limited and wait is not None:
            await self._end(waits.pop(thread.thread_id))
        self._checked[thread.thread_id] = thread.updated_at

    async def _resume(self, waits: list[LimitWait]) -> None:
        resumed_count = 0
        for provider in dict.fromkeys(wait.provider for wait in waits):
            if await asyncio.to_thread(_is_quota_missing, provider):
                continue
            for wait in waits:
                if wait.provider == provider and resumed_count < MAX_RESUMES_PER_PASS:
                    resumed_count += await self._send_on(wait)

    async def _send_on(self, wait: LimitWait) -> bool:
        """Whether the thread was sent on; its wait stays while the thread cannot take a message yet."""
        try:
            if await engine.latest_turn(wait.thread_id) != wait.turn_id:
                return False  # a newer turn, which the next pass checks
            key = f"{STATUS_KEY}:{wait.turn_id}"
            await thread_sends.send(self._pool, wait.thread_id, CONTINUE_MESSAGE, message_key=key)
            is_sent = True
        except (SessionBusy, MergeUnderway) as exc:  # kinds of `WorkspaceEnded` that pass
            self._failures.failed(wait.thread_id, str(exc))
            return False
        except (MessageAlreadySent, WorkspaceEnded, engine.ThreadNotFound):
            is_sent = False
        except Exception as exc:
            self._failures.failed(wait.thread_id, str(exc))
            return False
        self._failures.succeeded(wait.thread_id)
        await self._end(wait)
        return is_sent

    def _waits(self) -> list[LimitWait]:
        with self._pool.connection() as connection:
            rows = connection.execute("SELECT thread_id, turn_id, provider FROM thread_limit_waits ORDER BY noted_at").fetchall()
        return [LimitWait(*row) for row in rows]

    def _note(self, wait: LimitWait, used_up_until: datetime | None) -> None:
        with self._pool.connection() as connection:
            connection.execute(
                "INSERT INTO thread_limit_waits (thread_id, turn_id, provider) VALUES (%s, %s, %s)"
                " ON CONFLICT (thread_id) DO UPDATE SET turn_id = excluded.turn_id, provider = excluded.provider,"
                " noted_at = excluded.noted_at",
                (wait.thread_id, wait.turn_id, wait.provider),
            )
        if used_up_until is None:
            return
        text = f"Usage limit reached: continues by itself around {used_up_until.astimezone():%a %H:%M}"
        ThreadToolStatus(self._pool).set_line(wait.thread_id, STATUS_SERVER, STATUS_KEY, text, datetime.now(UTC))

    async def _end(self, wait: LimitWait) -> None:
        await asyncio.to_thread(self._forget, wait.thread_id)

    def _forget(self, thread_id: str) -> None:
        ThreadToolStatus(self._pool).set_line(thread_id, STATUS_SERVER, STATUS_KEY, None, datetime.now(UTC))
        with self._pool.connection() as connection:
            connection.execute("DELETE FROM thread_limit_waits WHERE thread_id = %s", (thread_id,))


def waiting_thread_ids(pool: ConnectionPool) -> set[str]:
    """The threads that go on by themselves once there is quota."""
    with pool.connection() as connection:
        return {row[0] for row in connection.execute("SELECT thread_id FROM thread_limit_waits").fetchall()}


def _is_resumable(thread: engine.ThreadSummary) -> bool:
    is_open = not thread.archived and not thread.is_read_only
    return thread.status == "failed" and is_open and not own_threads.is_foreign_thread(thread.thread_id)


def _used_up_until(provider: str) -> datetime | None:
    """None also for a provider that does not tell its quota: nobody could say when to go on."""
    try:
        return provider_usage.used_up_until(provider)
    except provider_usage.UsageUnavailable:
        return None


def _is_quota_missing(provider: str) -> bool:
    try:
        return provider_usage.used_up_until(provider) is not None
    except provider_usage.UsageUnavailable:
        return True


async def run_forever(pool: ConnectionPool) -> None:
    resumes = LimitResumes(pool)
    await repeat(resumes.tick, POLL_SECONDS, "The threads stopped by a usage limit could not be checked")
