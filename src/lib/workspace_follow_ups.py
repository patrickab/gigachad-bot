"""Carries on by itself what a click on Review or Merge started (contract workspace-follow-ups).

- Review (`brief`): ask the thread's agent for a brief, then start the review
- Merge (`fix`): watch the landing; one that failed on gates or a conflict goes to the agent with its detail unchanged,
  and the landing starts again once that turn completed and the thread is idle, at most `MAX_FIX_ATTEMPTS` times
  - After the last attempt, or a fix turn that did not complete, the user is told what still fails
  - Every other failure ends it silently: the workspace's `last_land` shows it

- Provides `start(pool, is_foreign_thread)`/`stop()` for the backend lifespan: `advance` every `POLL_SECONDS` in every
  worker. Without a pending follow-up a round is one indexed query: no factory or engine call. While a landing runs each
  round reads the workspace from the factory, which reports no end by itself
- The follow-up lives on the thread's row, written only through `lib.thread_workspaces`, so it survives a restart
- A step happens at most once, across workers and restarts:
  - One worker advances a thread's follow-up at a time: a Postgres advisory lock per thread, gone with its process
    (`thread_workspaces.follow_up_lock`, held by the Merge click too while it starts the landing)
  - A step with an effect (send the message, start the review or landing) is first claimed by `move_follow_up`, then run. Under the
    lock, a row found in a claimed step is one whose worker died in it: the effect is never repeated
- Rounds overlap, so a slow send or factory call of one thread holds back no other. A turn that still runs is not awaited:
  each round asks for its outcome anew, without the lock since asking has no effect
- However many follow-ups are pending, a round waits for the database off the event loop only, and a step at work keeps no
  pooled connection of its own
- A brief that cannot be had (message refused, turn failed, interrupted, empty, overdue) never keeps the review from
  starting without it
- A preview leaves the follow-ups of threads it did not create alone (`is_foreign_thread`, handed in by the backend)
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import contextlib
from datetime import UTC, datetime, timedelta
import logging
from typing import TYPE_CHECKING

from lib import engine, thread_sends, thread_workspaces
from lib.factory_cli import FactoryCallError, FactoryPluginMissing
from lib.thread_workspaces import WorkspaceEnded

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from lib.thread_workspaces import FollowUpStep, PendingFollowUp, WorkspaceLanding

log = logging.getLogger(__name__)

POLL_SECONDS = 2
# From the click, so it includes the turn that may run before the brief's.
BRIEF_TIME_LIMIT = timedelta(minutes=10)
BRIEF_REQUEST = (
    "The work in this workspace is about to be reviewed by a reviewer who has not seen this conversation. "
    "Write a concise brief for them: what I wanted, and which choices were deliberate. "
    "Answer with the brief only and change no files."
)
FIX_REQUEST = (
    "Merging this workspace failed. Fix the cause and commit the fix; the merge starts again by itself once you are done. "
    "What failed:"
)
_ENGINE_FAILURES = (engine.EngineRejected, engine.EngineUnavailable, engine.EngineBadResponse, engine.ThreadNotFound)
_FACTORY_FAILURES = (FactoryCallError, FactoryPluginMissing)

# Whether this process is a preview that did not create the thread.
IsForeignThread = Callable[[str], bool]


async def advance(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None:
    """Take the next step of every pending follow-up no other round is at."""
    follow_ups = await asyncio.to_thread(thread_workspaces.pending_follow_ups, pool)
    own_thread_ids = [thread_id for thread_id in follow_ups if not is_foreign_thread(thread_id)]
    await asyncio.gather(*(_advance_thread(pool, thread_id, follow_ups[thread_id]) for thread_id in own_thread_ids))


async def _advance_thread(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """Take the next step of the thread's follow-up under its lock; a failure is logged and leaves the others alone."""
    try:
        outcome = None
        if follow_up.step == "waiting":
            outcome = await _turn_outcome(thread_id, follow_up)
            if outcome is None:
                return
        async with thread_workspaces.follow_up_lock(pool, thread_id) as is_locked:
            if not is_locked:
                return
            # Read again: another round may have moved it on before this one got the lock.
            follow_ups = await asyncio.to_thread(thread_workspaces.pending_follow_ups, pool)
            if follow_ups.get(thread_id) == follow_up:
                await _advance_follow_up(pool, thread_id, follow_up, outcome)
    except Exception:
        log.exception("The workspace follow-up of thread %s failed", thread_id)


async def _advance_follow_up(
    pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp, outcome: engine.TurnOutcome | None
) -> None:
    """Take the follow-up's next step; *outcome* is how its turn ended, given in step `waiting` only."""
    match follow_up.kind:
        case "brief":
            await _advance_brief(pool, thread_id, follow_up, outcome)
        case "fix":
            await _advance_fix(pool, thread_id, follow_up, outcome)


async def _advance_brief(
    pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp, outcome: engine.TurnOutcome | None
) -> None:
    match follow_up.step:
        case "requested":
            await _ask_for_brief(pool, thread_id)
        case "asking":  # its worker died: the agent may have the message, so it is not sent again
            await _start_review(pool, thread_id, "asking", brief=None)
        case "waiting" if outcome is not None:
            brief = outcome.text if outcome.status == "completed" else None
            await _start_review(pool, thread_id, "waiting", brief)
        case "starting":
            await _settle_interrupted_start(pool, thread_id)


async def _ask_for_brief(pool: ConnectionPool, thread_id: str) -> None:
    if not await thread_workspaces.move_follow_up(pool, thread_id, "requested", "asking"):
        return
    try:
        mode: engine.SendMode = "prompt" if await _is_idle(thread_id) else "followUp"
        turn = await engine.send(thread_id, BRIEF_REQUEST, mode=mode)
    except _ENGINE_FAILURES as exc:
        log.warning("Thread %s took no request for a brief, its review starts without one: %s", thread_id, exc)
        await _start_review(pool, thread_id, "asking", brief=None)
        return
    await thread_workspaces.move_follow_up(pool, thread_id, "asking", "waiting", turn=turn)


async def _is_idle(thread_id: str) -> bool:
    thread = await engine.get_thread(thread_id)
    return thread.status in engine.TURN_STARTING_STATUSES


async def _turn_outcome(thread_id: str, follow_up: PendingFollowUp) -> engine.TurnOutcome | None:
    """How the turn the follow-up waits for ended; None while it may still end, also while the engine is down.

    A brief's turn that takes too long counts as failed.
    """
    if follow_up.turn is None:
        raise ValueError(f"The follow-up of thread {thread_id} waits for no turn")
    is_overdue = follow_up.kind == "brief" and datetime.now(UTC) - follow_up.requested_at > BRIEF_TIME_LIMIT
    outcome_while_open = engine.TurnOutcome(status="failed", text=None) if is_overdue else None
    try:
        return await engine.turn_outcome(thread_id, follow_up.turn) or outcome_while_open
    except engine.EngineUnavailable:
        return outcome_while_open
    except _ENGINE_FAILURES as exc:
        log.warning("The %s turn of thread %s cannot be read: %s", follow_up.kind, thread_id, exc)
        return engine.TurnOutcome(status="failed", text=None)


async def _start_review(pool: ConnectionPool, thread_id: str, from_step: FollowUpStep, brief: str | None) -> None:
    """Start the review and end the follow-up; the user is told when the factory refuses it."""
    if not await thread_workspaces.move_follow_up(pool, thread_id, from_step, "starting"):
        return
    try:
        workspace = await thread_workspaces.workspace_of(pool, thread_id)
        if workspace is not None and not workspace.is_ended:
            await thread_workspaces.review(pool, thread_id, brief)
    except _FACTORY_FAILURES as exc:
        await thread_workspaces.tell(pool, thread_id, f"The review did not start: {exc}")
    await thread_workspaces.end_follow_up(pool, thread_id)


async def _settle_interrupted_start(pool: ConnectionPool, thread_id: str) -> None:
    """End a follow-up whose worker died starting the review; the user is told unless the review visibly runs."""
    workspace = await thread_workspaces.workspace_of(pool, thread_id)
    if workspace is not None and not workspace.is_ended and workspace.state != "reviewing":
        text = "The review was interrupted while it started. Click Review again unless its result is already there."
        await thread_workspaces.tell(pool, thread_id, text)
    await thread_workspaces.end_follow_up(pool, thread_id)


async def _advance_fix(
    pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp, outcome: engine.TurnOutcome | None
) -> None:
    match follow_up.step:
        case "starting":
            await _settle_interrupted_landing(pool, thread_id)
        case "landing":
            await _act_on_landing_end(pool, thread_id, follow_up)
        case "asking":  # its worker died: the agent may have the message, so it is not sent again
            await _give_up_fix(pool, thread_id, "Asking the agent for a fix was interrupted, so the merge is not tried again.")
        case "waiting" if outcome is not None:
            await _act_on_fix_end(pool, thread_id, outcome)


async def _act_on_landing_end(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """Once the landing ended: ask for a fix, tell the user after the last attempt, or end when no fix can help."""
    workspace = await thread_workspaces.workspace_of(pool, thread_id)
    # Reading an ended workspace already ended its follow-up.
    if workspace is None or workspace.is_ended or workspace.state == "landing":
        return
    landing = workspace.last_land
    if landing is None or not landing.is_fixable:
        await thread_workspaces.end_follow_up(pool, thread_id)
    elif follow_up.next_attempt is None:
        why = f"The merge failed again after {follow_up.attempt} fixes by the agent."
        await _give_up_fix(pool, thread_id, why)
    else:
        await _ask_for_fix(pool, thread_id, landing, follow_up.next_attempt)


async def _ask_for_fix(pool: ConnectionPool, thread_id: str, landing: WorkspaceLanding, attempt: int) -> None:
    if not await thread_workspaces.move_follow_up(pool, thread_id, "landing", "asking", attempt=attempt):
        return
    try:
        mode: engine.SendMode = "prompt" if await _is_idle(thread_id) else "followUp"
        request = f"{FIX_REQUEST}\n\n{landing.detail}"
        turn = await thread_sends.send(pool, thread_id, request, mode=mode, continue_after_landing=False)
    except WorkspaceEnded:  # its follow-up ended with it; one that landed meanwhile needs no fix
        return
    except (*_ENGINE_FAILURES, *_FACTORY_FAILURES) as exc:
        await _give_up_fix(pool, thread_id, f"The agent could not be asked to fix the failed merge: {exc}")
        return
    await thread_workspaces.move_follow_up(pool, thread_id, "asking", "waiting", turn=turn)


async def _act_on_fix_end(pool: ConnectionPool, thread_id: str, outcome: engine.TurnOutcome) -> None:
    """Land again when the fix's turn completed and the thread is idle; a turn that ended otherwise ends the attempts."""
    if outcome.status != "completed":
        why = f"The agent's fix of the failed merge ended {outcome.status}, so the merge is not tried again."
        await _give_up_fix(pool, thread_id, why)
        return
    if await _is_idle(thread_id):
        await _land_again(pool, thread_id)


async def _land_again(pool: ConnectionPool, thread_id: str) -> None:
    """Start the landing again; the user is told when the factory refuses it."""
    if not await thread_workspaces.move_follow_up(pool, thread_id, "waiting", "starting"):
        return
    try:
        workspace = await thread_workspaces.workspace_of(pool, thread_id)
        if workspace is not None and not workspace.is_ended:
            await thread_workspaces.start_landing(pool, thread_id)
    except _FACTORY_FAILURES as exc:
        await thread_workspaces.tell(pool, thread_id, f"The merge did not start again: {exc}")
        await thread_workspaces.end_follow_up(pool, thread_id)


async def _give_up_fix(pool: ConnectionPool, thread_id: str, why: str) -> None:
    """End the attempts to land; the user is told *why* and what still fails."""
    workspace = await thread_workspaces.workspace_of(pool, thread_id)
    if workspace is not None and not workspace.is_ended and workspace.last_land is not None:
        text = f"{why} What fails:\n\n{workspace.last_land.detail}"
        await thread_workspaces.tell(pool, thread_id, text)
    await thread_workspaces.end_follow_up(pool, thread_id)


async def _settle_interrupted_landing(pool: ConnectionPool, thread_id: str) -> None:
    """Go on with a landing whose worker died starting it when it visibly runs; else end, and the user is told."""
    workspace = await thread_workspaces.workspace_of(pool, thread_id)
    if workspace is None or workspace.is_ended:
        return
    if workspace.state == "landing":
        await thread_workspaces.move_follow_up(pool, thread_id, "starting", "landing")
        return
    text = "The merge was interrupted while it started. Click Merge again."
    await thread_workspaces.tell(pool, thread_id, text)
    await thread_workspaces.end_follow_up(pool, thread_id)


async def _advance_quietly(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None:
    try:
        await advance(pool, is_foreign_thread)
    except Exception:
        log.exception("Advancing the workspace follow-ups failed")


async def _advance_forever(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None:
    async with asyncio.TaskGroup() as rounds:
        while True:
            rounds.create_task(_advance_quietly(pool, is_foreign_thread))
            await asyncio.sleep(POLL_SECONDS)


_driver: asyncio.Task[None] | None = None


def start(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None:
    """Advance the pending follow-ups in the background, for the backend's lifetime."""
    global _driver
    _driver = asyncio.create_task(_advance_forever(pool, is_foreign_thread), name="workspace-follow-ups")


async def stop() -> None:
    global _driver
    if _driver:
        _driver.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _driver
        _driver = None
