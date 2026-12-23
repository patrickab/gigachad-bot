"""Carries on by itself what a review or merge started, by the agent's tools or a click (contract workspace-follow-ups).

- Review (`review`): watch it, then hand its result to the thread's agent with what to do next
  - Changes requested: fix and review again or, after `MAX_REVIEWS`, leave the decision to the user
  - Approved: fix what is left. The merge follows once that turn completed, unless the user wrote since the review started
- Merge (`fix`): a scheduled one lands once its turn completed and the thread is idle. Watch the landing; one that
  failed on gates or a conflict goes to the agent with its detail unchanged, and the landing starts again once that turn
  completed and the thread is idle, at most `MAX_FIX_ATTEMPTS` times
  - After a conflict the target is merged into the worktree first, so the agent finds the markers
  - After the last attempt, or a fix turn that did not complete, the user is told what still fails
  - Every other failure ends it silently: the workspace's `last_land` shows it
- What the agent gets is injected context (`engine.inject`), never a user message

- Provides `start(pool, is_foreign_thread)`/`stop()` for the backend lifespan: `advance` every `POLL_SECONDS` in every
  worker. Without a pending follow-up a round is one indexed query: no factory or engine call. While a review or landing runs
  each round reads the workspace from the factory, which reports no end by itself
- The follow-up lives on the thread's row, written only through `lib.thread_workspaces`, so it survives a restart
- A step happens at most once, across workers and restarts:
  - One worker advances a thread's follow-up at a time: a Postgres advisory lock per thread, gone with its process
    (`thread_workspaces.follow_up_lock`, held by the Merge click too while it starts the landing)
  - A step with an effect (tell the agent, start the review or landing) is first claimed by `move_follow_up`, then run. Under the
    lock, a row found in a claimed step is one whose worker died in it: the effect is never repeated
  - A review's result that provably did not reach the engine is offered again, since the agent waits for it
- Rounds overlap, so a slow send or factory call of one thread holds back no other. A turn that still runs is not awaited:
  each round asks for its outcome anew, without the lock since asking has no effect
- However many follow-ups are pending, a round waits for the database off the event loop only, and a step at work keeps no
  pooled connection of its own
- A preview leaves the follow-ups of threads it did not create alone (`is_foreign_thread`, handed in by the backend)
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import contextlib
import logging
import re
from typing import TYPE_CHECKING, Literal

from lib import engine, thread_workspaces
from lib.factory_cli import FactoryCallError, FactoryPluginMissing
from lib.thread_workspaces import MAX_REVIEWS

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from lib.thread_workspaces import PendingFollowUp, ThreadWorkspace, WorkspaceConflict, WorkspaceLanding, WorkspaceReview

log = logging.getLogger(__name__)

POLL_SECONDS = 2
_FINDING_SEVERITY = re.compile(r" (blocker|major|minor): ")
_ENGINE_CONFLICT = "conflict"
FIX_REQUEST = (
    "Merging this workspace failed. Fix the cause and commit the fix; the merge starts again by itself once you are done. "
    "What failed:"
)
CONFLICT_HINT = (
    "Files with conflict markers are ready to resolve. If there are none, commit your work, run `git merge {target}` in this "
    "worktree and resolve what it reports."
)
_ENGINE_FAILURES = (engine.EngineRejected, engine.EngineUnavailable, engine.EngineBadResponse, engine.ThreadNotFound)
# With `_ENGINE_CONFLICT`, the only failures that prove the engine did not take the text.
_UNDELIVERED = (engine.EngineUnreached, engine.EngineOutdated)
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
        case "review":
            await _advance_review(pool, thread_id, follow_up)
        case "fix":
            await _advance_fix(pool, thread_id, follow_up, outcome)


async def _advance_review(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    match follow_up.step:
        case "starting":
            await _settle_interrupted_start(pool, thread_id, "reviewing", "The review was interrupted while it started.")
        case "reviewing":
            await _act_on_review_end(pool, thread_id, follow_up)
        case "telling":  # its worker died: the agent may have the result, so it is not told again
            await _leave_review_to_user(pool, thread_id, "handing its result to the agent was interrupted")


async def _act_on_review_end(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """Once the review ended, hand its result to the agent; one that provably did not reach it is offered again."""
    workspace = await thread_workspaces.workspace_of(pool, thread_id)
    # Reading an ended workspace already ended its follow-up.
    if workspace is None or workspace.is_ended or workspace.state == "reviewing":
        return
    review = workspace.review
    if review is None or review.state != "done":
        await thread_workspaces.end_follow_up(pool, thread_id)
        return
    if not await thread_workspaces.move_follow_up(pool, thread_id, "reviewing", "telling"):
        return
    number = follow_up.attempt or 1
    try:
        is_approved = review.verdict == "approve"
        outcome: engine.InjectionOutcome = "success" if is_approved else "warning"
        text = _review_result(review, number, is_merge_called_off=follow_up.is_merge_called_off)
        turn = await engine.inject(thread_id, text, _review_summary(review, number), outcome)
    except _ENGINE_FAILURES as exc:
        is_undelivered = isinstance(exc, _UNDELIVERED) or getattr(exc, "code", None) == _ENGINE_CONFLICT
        if is_undelivered:
            await thread_workspaces.move_follow_up(pool, thread_id, "telling", "reviewing")
        else:
            await _leave_review_to_user(pool, thread_id, f"the agent could not be given its result: {exc}")
        return
    if is_approved and await thread_workspaces.merge_after_review(pool, thread_id, turn):
        return
    await thread_workspaces.end_follow_up(pool, thread_id)


def _review_summary(review: WorkspaceReview, number: int) -> str:
    """The user's line: the verdict and how many findings of each severity."""
    severities = [match[1] for finding in review.findings if (match := _FINDING_SEVERITY.search(finding))]
    counts = [f"{severities.count(severity)} {severity}" for severity in ("blocker", "major", "minor") if severity in severities]
    verdict = "approved" if review.verdict == "approve" else "changes requested"
    return ", ".join([f"Review {number} of {MAX_REVIEWS}: {verdict}", *counts])


def _review_result(review: WorkspaceReview, number: int, *, is_merge_called_off: bool) -> str:
    """The agent's text: the verdict, every finding and what to do next."""
    findings = "\n".join(f"- {finding}" for finding in review.findings) or "No findings."
    is_approved = review.verdict == "approve"
    verdict = "approved." if is_approved else "changes requested."
    if is_approved and is_merge_called_off:
        way_on = (
            "The user wrote during the review, so no merge follows by itself. Tell them the result, and call "
            "`review_fix_merge` again only if they still want the merge."
        )
    elif is_approved:
        way_on = (
            "The merge starts by itself once this turn ended. Before that, fix the findings that are valid and small, run the "
            "checks and commit: no further review follows. Then finish with a summary: what merges now and which findings stay open."
        )
    elif number < MAX_REVIEWS:
        way_on = (
            "Check each finding against the code. Fix the valid ones, run the checks, commit, and call `review_fix_merge` again "
            "with a brief that names what you fixed and which findings you reject and why. Ask the user instead when a finding "
            "needs their decision or their last message objects to going on."
        )
    else:
        way_on = "Change nothing and do not merge: tell the user what stays open and what you recommend, and let them decide."
    return f"Review {number} of {MAX_REVIEWS} ended: {verdict}\n\n{findings}\n\n{way_on}"


async def _leave_review_to_user(pool: ConnectionPool, thread_id: str, why: str) -> None:
    await thread_workspaces.tell(pool, thread_id, f"The review ended, but {why}. The workspace menu shows its findings.")
    await thread_workspaces.end_follow_up(pool, thread_id)


async def _settle_interrupted_start(
    pool: ConnectionPool, thread_id: str, job: Literal["reviewing", "landing"], text: str
) -> None:
    """Go on with a job whose worker died starting it when it visibly runs; else end, and the user is told *text*."""
    workspace = await thread_workspaces.workspace_of(pool, thread_id)
    if workspace is None or workspace.is_ended:
        return
    if workspace.state == job:
        await thread_workspaces.move_follow_up(pool, thread_id, "starting", job)
        return
    await thread_workspaces.tell(pool, thread_id, f"{text} Start it again.")
    await thread_workspaces.end_follow_up(pool, thread_id)


async def _is_idle(thread_id: str) -> bool:
    thread = await engine.get_thread(thread_id)
    return thread.status in engine.TURN_STARTING_STATUSES


async def _turn_outcome(thread_id: str, follow_up: PendingFollowUp) -> engine.TurnOutcome | None:
    """How the turn the follow-up waits for ended; None while it may still end, also while the engine is down."""
    if follow_up.turn is None:
        raise ValueError(f"The follow-up of thread {thread_id} waits for no turn")
    try:
        return await engine.turn_outcome(thread_id, follow_up.turn)
    except engine.EngineUnavailable:
        return None
    except _ENGINE_FAILURES as exc:
        log.warning("The turn a merge of thread %s waits for cannot be read: %s", thread_id, exc)
        return engine.TurnOutcome(status="failed", text=None)


async def _advance_fix(
    pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp, outcome: engine.TurnOutcome | None
) -> None:
    match follow_up.step:
        case "starting":
            await _settle_interrupted_start(pool, thread_id, "landing", "The merge was interrupted while it started.")
        case "landing":
            await _act_on_landing_end(pool, thread_id, follow_up)
        case "asking":  # its worker died: the agent may have the message, so it is not sent again
            await _give_up_fix(pool, thread_id, "Asking the agent for a fix was interrupted, so the merge is not tried again.")
        case "waiting" if outcome is not None:
            await _act_on_turn_end(pool, thread_id, follow_up, outcome)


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
        await _ask_for_fix(pool, thread_id, workspace, landing, follow_up.next_attempt)


async def _ask_for_fix(
    pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace, landing: WorkspaceLanding, attempt: int
) -> None:
    if not await thread_workspaces.move_follow_up(pool, thread_id, "landing", "asking", attempt=attempt):
        return
    text = f"{FIX_REQUEST}\n\n{landing.detail}"
    conflict = None
    if landing.reason == "conflict":
        text += f"\n\n{CONFLICT_HINT.format(target=workspace.target)}"
        conflict = await _merge_target_in(pool, thread_id, workspace)
    try:
        turn = await engine.inject(thread_id, text, "Merge failed, a fix is requested", "error")
    except _ENGINE_FAILURES as exc:
        if conflict is not None:
            await thread_workspaces.untell_conflict(pool, thread_id, conflict)
        await _give_up_fix(pool, thread_id, f"The agent could not be asked to fix the failed merge: {exc}")
        return
    await thread_workspaces.move_follow_up(pool, thread_id, "asking", "waiting", turn=turn)


async def _merge_target_in(
    pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace
) -> WorkspaceConflict | None:
    """Sync the idle thread's worktree so that it holds the conflict's markers; a failure leaves that to the agent."""
    try:
        if await _is_idle(thread_id):
            return await thread_workspaces.conflict_to_tell(pool, thread_id, workspace)
    except (*_ENGINE_FAILURES, *_FACTORY_FAILURES) as exc:
        log.warning("The target of thread %s's workspace was not merged in before the fix: %s", thread_id, exc)
    return None


async def _act_on_turn_end(
    pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp, outcome: engine.TurnOutcome
) -> None:
    """Land once the turn that fixed or scheduled the merge completed and the thread is idle; any other end calls it off."""
    if outcome.status != "completed" and follow_up.is_scheduled_merge:
        await thread_workspaces.tell(pool, thread_id, f"The merge was called off: the agent's turn ended {outcome.status}.")
        await thread_workspaces.end_follow_up(pool, thread_id)
        return
    if outcome.status != "completed":
        why = f"The agent's fix of the failed merge ended {outcome.status}, so the merge is not tried again."
        await _give_up_fix(pool, thread_id, why)
        return
    if await _is_idle(thread_id):
        await _start_landing(pool, thread_id)


async def _start_landing(pool: ConnectionPool, thread_id: str) -> None:
    """Start the landing; the user is told when the factory refuses it."""
    if not await thread_workspaces.move_follow_up(pool, thread_id, "waiting", "starting"):
        return
    try:
        workspace = await thread_workspaces.workspace_of(pool, thread_id)
        if workspace is not None and not workspace.is_ended:
            await thread_workspaces.start_landing(pool, thread_id)
    except _FACTORY_FAILURES as exc:
        await thread_workspaces.tell(pool, thread_id, f"The merge did not start: {exc}")
        await thread_workspaces.end_follow_up(pool, thread_id)


async def _give_up_fix(pool: ConnectionPool, thread_id: str, why: str) -> None:
    """End the attempts to land; the user is told *why* and what still fails."""
    workspace = await thread_workspaces.workspace_of(pool, thread_id)
    if workspace is not None and not workspace.is_ended and workspace.last_land is not None:
        text = f"{why} What fails:\n\n{workspace.last_land.detail}"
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
