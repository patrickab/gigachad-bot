"""Runs the scheduled tasks: starts what is due and follows each run's turn to its end.

A run whose start failed without effect, the engine unreached or its lock not taken, becomes due again unless started by
hand. Any other failure ends it with its reason. A task whose thread is gone or archived is paused.
"""

import asyncio
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from datetime import timedelta
import logging
from pathlib import Path
from uuid import UUID
from zoneinfo import ZoneInfo

from psycopg_pool import ConnectionPool

from lib.foundation.background import repeat
from lib.threads import engine, scheduled_tasks, spare_threads, thread_sends
from lib.threads.scheduled_tasks import ClaimedRun
from lib.threads.workspace_follow_up_store import follow_up_lock

log = logging.getLogger(__name__)

POLL_SECONDS = 10
# A run just claimed is not locked yet, so a free lock says nothing about a young one.
LOCK_EXPECTED_AFTER = timedelta(minutes=15)
STOP_GRACE_SECONDS = 10

_starts: set[asyncio.Task[None]] = set()


class ThreadGone(Exception):
    """The task's thread cannot take a message again."""


def begin(pool: ConnectionPool, run: ClaimedRun, *, is_manual: bool = False) -> None:
    """Start the claimed *run* in the background; the end of `run_forever` waits for it."""
    start = asyncio.create_task(_start(pool, run, is_manual=is_manual), name=f"scheduled-run-{run.id}")
    _starts.add(start)
    start.add_done_callback(_starts.discard)


def _start_lock(pool: ConnectionPool, run_id: UUID) -> AbstractAsyncContextManager[bool]:
    """Held by the worker that starts the run, and free once that worker is gone."""
    return follow_up_lock(pool, f"scheduled-run.{run_id}")


async def _start(pool: ConnectionPool, run: ClaimedRun, *, is_manual: bool) -> None:
    async with AsyncExitStack() as held_locks:
        try:
            await held_locks.enter_async_context(_start_lock(pool, run.id))
        except Exception as exc:
            log.warning("The start lock of scheduled task %s could not be taken: %s", run.task_id, exc)
            await _end_start_without_effect(pool, run, exc, is_manual=is_manual)
            return
        # Outside the `try`: a failing release must not give back the claim of a sent prompt.
        await _send_prompt(pool, run, is_manual=is_manual)


async def _send_prompt(pool: ConnectionPool, run: ClaimedRun, *, is_manual: bool) -> None:
    """Bring the run's prompt to its thread, a new one if the task names none, and record how that went."""
    thread_id = run.definition.thread_id
    try:
        if thread_id is None:
            thread_id = await _new_thread(pool, run)
        else:
            await _require_usable(thread_id)
        # Queued: a thread at work gets it after its turn, an idle one starts at once.
        turn_id = await thread_sends.send(pool, thread_id, _message(run), mode="followUp")
        await asyncio.to_thread(scheduled_tasks.mark_running, pool, run.id, thread_id, turn_id)
    except ThreadGone as exc:
        await asyncio.to_thread(scheduled_tasks.finish, pool, run.id, "failed", str(exc))
        await asyncio.to_thread(scheduled_tasks.pause, pool, run.task_id)
    except Exception as exc:
        is_without_effect = isinstance(exc, engine.EngineUnreached) and thread_id == run.definition.thread_id
        if is_without_effect:
            await _end_start_without_effect(pool, run, exc, is_manual=is_manual)
        else:
            await _fail_start(pool, run, exc, thread_id)


async def _end_start_without_effect(pool: ConnectionPool, run: ClaimedRun, error: Exception, *, is_manual: bool) -> None:
    """Leave a due run to be claimed again; a manual one fails."""
    if is_manual:
        await _fail_start(pool, run, error, run.definition.thread_id)
    else:
        await asyncio.to_thread(scheduled_tasks.return_claim, pool, run)


async def _fail_start(pool: ConnectionPool, run: ClaimedRun, error: Exception, thread_id: str | None) -> None:
    log.warning("Scheduled task %s did not start: %s", run.task_id, error)
    reason = str(error) or type(error).__name__
    await asyncio.to_thread(scheduled_tasks.finish, pool, run.id, "failed", reason, thread_id=thread_id)


async def _new_thread(pool: ConnectionPool, run: ClaimedRun) -> str:
    definition = run.definition
    summary = await spare_threads.start_thread(
        pool,
        run.user_id,
        Path(definition.cwd or ""),
        role=engine.CODING_ROLE,
        model=definition.model,
        agent=None,
        title=definition.title,
        branch=None,
    )
    return summary.thread_id


async def _require_usable(thread_id: str) -> None:
    try:
        thread = await engine.get_thread(thread_id)
    except engine.ThreadNotFound as exc:
        raise ThreadGone("The session was deleted") from exc
    if thread.archived:
        raise ThreadGone("The session is archived")


def _message(run: ClaimedRun) -> str:
    # The prompt first, since a skill call counts only at a message's start.
    due = run.due_at.astimezone(ZoneInfo(run.definition.schedule.timezone))
    return f'{run.definition.prompt}\n\n(Scheduled task "{run.definition.title}", due {due:%Y-%m-%d %H:%M %Z})'


async def _fail_lost_starts(pool: ConnectionPool) -> None:
    """End the runs whose worker died while starting them. None is repeated: its prompt may have arrived."""
    for run_id in await asyncio.to_thread(scheduled_tasks.starts_older_than, pool, LOCK_EXPECTED_AFTER):
        async with _start_lock(pool, run_id) as is_worker_gone:
            if is_worker_gone:
                await asyncio.to_thread(scheduled_tasks.fail_lost_start, pool, run_id)


async def tick(pool: ConnectionPool, *, fires_due: bool = True) -> None:
    """Start every due task, if it *fires_due*, and record the runs that ended."""
    await _fail_lost_starts(pool)
    # Claimed before any starts: a start that returns its claim would make the task due again within this pass.
    claimed: list[ClaimedRun] = []
    try:
        while fires_due and (run := await asyncio.to_thread(scheduled_tasks.claim_due, pool)):
            claimed.append(run)
    finally:
        for run in claimed:
            begin(pool, run)
    for run_id, thread_id, turn_id in await asyncio.to_thread(scheduled_tasks.running, pool):
        try:
            outcome = await engine.turn_outcome(thread_id, turn_id)
        except engine.ThreadNotFound:
            reason = "The session or this run's turn in it no longer exists"
            await asyncio.to_thread(scheduled_tasks.finish, pool, run_id, "failed", reason)
        except Exception as exc:
            log.warning("The scheduled run %s could not be followed: %s", run_id, exc)
        else:
            if outcome is not None:
                await asyncio.to_thread(scheduled_tasks.finish, pool, run_id, outcome.status)


async def run_forever(pool: ConnectionPool, *, fires_due: bool) -> None:
    """Check the tasks until cancelled, then let the runs being started reach their thread."""
    try:
        await repeat(lambda: tick(pool, fires_due=fires_due), POLL_SECONDS, "The scheduled tasks could not be checked")
    finally:
        if _starts:
            await asyncio.wait(_starts, timeout=STOP_GRACE_SECONDS)
