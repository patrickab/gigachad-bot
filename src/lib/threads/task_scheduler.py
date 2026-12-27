"""Runs the scheduled tasks (`lib.threads.scheduled_tasks`): starts what is due and follows each run's turn to its end.

- `run_forever` is the background job of every worker (`backend.server`): PostgreSQL gives each due slot to one of them
- A preview starts nothing by itself (`fires_due=False`), but follows the runs asked for by hand (`begin`)
- A run without the engine in reach goes back to being due; any other failure ends the run with its reason
- A task whose thread is gone or archived is paused, since no later run can succeed
- A prompt into an existing thread counts as a message of the user (`thread_sends.send`): it goes where the thread's next turn
  belongs, and takes the place of a turn planned for after a landing (`thread_workspaces`)
- The agent is told that the message is a scheduled one: nobody may be there to answer
"""

import asyncio
from datetime import timedelta
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

from psycopg_pool import ConnectionPool

from lib.foundation.background import repeat
from lib.threads import engine, scheduled_tasks, spare_threads, thread_sends
from lib.threads.scheduled_tasks import ClaimedRun

log = logging.getLogger(__name__)

POLL_SECONDS = 10
# Opening a worktree and starting a harness take a minute at most.
START_LOST_AFTER = timedelta(minutes=15)
STOP_GRACE_SECONDS = 10

_starts: set[asyncio.Task[None]] = set()


class ThreadGone(Exception):
    """The task's thread cannot take a message again."""


def begin(pool: ConnectionPool, run: ClaimedRun, *, is_manual: bool = False) -> None:
    """Start the claimed *run* in the background; the end of `run_forever` waits for it."""
    start = asyncio.create_task(_start(pool, run, is_manual=is_manual), name=f"scheduled-run-{run.id}")
    _starts.add(start)
    start.add_done_callback(_starts.discard)


async def _start(pool: ConnectionPool, run: ClaimedRun, *, is_manual: bool) -> None:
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
        if is_without_effect and not is_manual:
            await asyncio.to_thread(scheduled_tasks.return_claim, pool, run)
            return
        log.warning("Scheduled task %s did not start: %s", run.task_id, exc)
        reason = str(exc) or type(exc).__name__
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
    """The prompt first, since a skill call counts only at a message's start."""
    due = run.due_at.astimezone(ZoneInfo(run.definition.schedule.timezone))
    return f'{run.definition.prompt}\n\n(Scheduled task "{run.definition.title}", due {due:%Y-%m-%d %H:%M %Z})'


async def tick(pool: ConnectionPool, *, fires_due: bool = True) -> None:
    """Start every due task, if it *fires_due*, and record the runs that ended."""
    await asyncio.to_thread(scheduled_tasks.fail_lost_starts, pool, START_LOST_AFTER)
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
    """The background job; cancelled, it claims nothing more and lets the runs under way reach their thread."""
    try:
        await repeat(lambda: tick(pool, fires_due=fires_due), POLL_SECONDS, "The scheduled tasks could not be checked")
    finally:
        if _starts:
            await asyncio.wait(_starts, timeout=STOP_GRACE_SECONDS)
