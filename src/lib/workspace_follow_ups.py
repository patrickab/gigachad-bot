"""Carries on by itself what a review or merge started, by the agent's tools or a click (contract workspace-follow-ups).

- Review (`review`): watch it, then hand its result to the thread's agent with what to do next
  - Changes requested: fix and review again or, after `MAX_REVIEWS`, leave the decision to the user
  - Approved: fix what is left. The merge follows once that turn completed, unless the agent held it for the user (`hold_merge`)
- Merge (`fix`): a scheduled one lands once its turn and the latest one completed and the thread is idle. Watch the landing; one that
  failed on gates or a conflict goes to the agent with its detail unchanged, and the landing starts again once that turn
  completed and the thread is idle, at most `MAX_FIX_ATTEMPTS` times
  - After a conflict the target is merged into the worktree first, so the agent finds the markers
  - After the last attempt, or a fix turn that did not complete, the user is told what still fails
  - Every other failure ends it: the workspace's `last_land` shows it, and a notice when the agent was to be woken after it
- Planned turn (`continue`): after a landing the agent is woken, where its review request chose (`new_worktree`)
  - With it: in a fresh workspace, for the work it planned for after the merge
  - Without: in the repository's folder, to report to the user what the whole session did, with its notes if it left any
  - Tried again while the engine is down or a turn runs, and within `MAX_WAKE_TRIES` without a free slot or when the thread
    cannot be moved. Any other failure ends it and the user is told
- Parking (`park_unused`, every `PARK_SECONDS`): an open workspace gives its slot back once its threads rested for
  `PARK_AFTER`. Its work stays on its branch, where the next message goes on. Not with a merge to follow, a conflict or a
  process at work in the folder
- What the agent gets is injected context (`engine.inject`), never a user message
- Target branches (`follow_targets`, every `FOLLOW_SECONDS`): the factory keeps every worktree up to the branch it lands on.
  The backend adds what only a host can
  - `report_moved_targets`: a target branch that moved is reported, since the factory sees only its own landings by itself
  - `tell_conflicts`: a conflict a sync left goes to the opener's agent once all threads of the folder are idle, each one once.
    The folder's lock (`thread_workspaces.folder_lock`) keeps it apart from a message being sent

- Provides `start(pool, is_foreign_thread)`/`stop()` for the backend lifespan: `advance` every `POLL_SECONDS` in every
  worker. Without a pending follow-up a round is one indexed query: no factory or engine call. While a review or landing runs
  each round reads the workspace, which starts a factory process only as `thread_workspaces.factory_view` needs one
- The follow-up lives on the thread's row, written only through `lib.thread_workspaces`, so it survives a restart
- A step happens at most once, across workers and restarts:
  - One worker advances a thread's follow-up at a time: a Postgres advisory lock per thread, gone with its process
    (`thread_workspaces.follow_up_lock`, held by the Merge click too while it starts the landing)
  - A step with an effect (tell the agent, start the review or landing) is first claimed by `move_follow_up`, then run. Under the
    lock, a row found in a claimed step is one whose worker died in it: the effect is never repeated
  - A review's result that provably did not reach the engine is offered again, since the agent waits for it
- Rounds overlap, so a slow send or factory call of one thread holds back no other. A turn that still runs is not awaited:
  each round asks for its outcome anew, without the lock since asking has no effect. The outcome, also a failed turn's,
  comes only once the thread runs no turn
- A step that raised is tried again without end, after a pause that doubles up to `MAX_RETRY_SECONDS`; only its first failure is
  logged with a traceback. Each worker keeps its own pauses in memory, and a follow-up that moved on starts without one
- However many follow-ups are pending, a round waits for the database off the event loop only, and a step at work keeps no
  pooled connection of its own
- A preview leaves the follow-ups of threads it did not create alone (`is_foreign_thread`, handed in by the backend)
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import contextlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Literal

import psycopg

from lib import engine, factory_cli, thread_workspaces
from lib.factory_cli import FactoryCallError, FactoryPluginMissing
from lib.factory_preview import PreviewError
from lib.git import git_ok, git_text
from lib.thread_workspaces import MAX_REVIEWS, WorkspaceEnded
from lib.upstream import UpstreamContractError, UpstreamRequestFailed

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool
    from pydantic import JsonValue

    from lib.thread_workspaces import (
        PendingFollowUp,
        RestingWorkspace,
        ThreadWorkspace,
        WorkspaceConflict,
        WorkspaceLanding,
        WorkspaceReview,
    )

log = logging.getLogger(__name__)

POLL_SECONDS = 2
MAX_RETRY_SECONDS = 60
FOLLOW_SECONDS = 30
PARK_SECONDS = 600
PARK_AFTER = timedelta(hours=1)
# One per round while nothing is opened: the factory reports a landing before it frees the landed workspace's slot.
MAX_WAKE_TRIES = 15
MOVE_FAILURE_TRIES = 5  # each such try opened a real worktree, so only three of them
_FACTORY_BUSY = "busy"
CONFLICT_ONLY = (
    "The user did not write: this is only about the conflict. Keep what both sides intended, run the checks for the files you "
    "resolved, commit, then end your turn with one short line. Start no other work, and leave open questions to the user open. "
    "If the two sides contradict each other, change nothing and ask the user."
)
PLANNED_TURN = (
    "The user did not write: the merge you asked for is done, and this turn is for the work you planned for after it. Go on with "
    "it now. Your plan:"
)
REPORT_TURN = (
    "The user did not write: your work landed on `{target}` and nothing is left to do. Report to the user with a concise summary of "
    "what this entire session did, every earlier merge included: the outcome first, then what they need to know or decide, such as "
    "review findings left open. Write it from what you know. Change no files and start no other work: your worktree is gone and "
    "you are in the repository's main checkout."
)
NOTED_TURN = (
    "The user did not write: your work landed on `{target}`. Your worktree is gone and you are in the repository's main "
    "checkout: change no files in it. Do now what your notes below ask for as far as it needs no such change, then report to the "
    "user with a concise summary: the outcome first, then what is left or needs their decision. Your notes for after the merge:"
)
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
_UNREADABLE_WORKSPACE = (*_FACTORY_FAILURES, UpstreamContractError, UpstreamRequestFailed)


def _is_undelivered(exc: Exception) -> bool:
    """Whether the failed injection certainly gave the agent nothing."""
    return isinstance(exc, _UNDELIVERED) or getattr(exc, "code", None) == _ENGINE_CONFLICT


class _NotInRepositoryYet(WorkspaceEnded):
    """The landed thread still has its slot as its folder, which other work may get."""

    def __init__(self) -> None:
        super().__init__("The session could not be moved to the repository's folder.")


# Whether this process is a preview that did not create the thread.
IsForeignThread = Callable[[str], bool]


@dataclass(frozen=True)
class _FailedStep:
    follow_up: PendingFollowUp
    pause_seconds: float
    retry_at: float  # on the monotonic clock


_failed_steps: dict[str, _FailedStep] = {}  # by thread


async def advance(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None:
    """Take the next step of every pending follow-up no other round is at."""
    follow_ups = await asyncio.to_thread(thread_workspaces.pending_follow_ups, pool)
    own_thread_ids = [thread_id for thread_id in follow_ups if not is_foreign_thread(thread_id)]
    await asyncio.gather(*(_advance_thread(pool, thread_id, follow_ups[thread_id]) for thread_id in own_thread_ids))


async def _advance_thread(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """Take the next step of the thread's follow-up under its lock; a failure is logged and leaves the others alone."""
    failed = _failed_steps.get(thread_id)
    if failed and failed.follow_up != follow_up:
        failed = None
    if failed and time.monotonic() < failed.retry_at:
        return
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
                _failed_steps.pop(thread_id, None)
    except Exception as exc:
        pause_seconds = min(2 * (failed.pause_seconds if failed else POLL_SECONDS), MAX_RETRY_SECONDS)
        _failed_steps[thread_id] = _FailedStep(follow_up, pause_seconds, time.monotonic() + pause_seconds)
        message = "The workspace follow-up of thread %s failed, next try in %s s: %r"
        log.error(message, thread_id, pause_seconds, exc, exc_info=failed is None)


async def _advance_follow_up(
    pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp, outcome: engine.TurnOutcome | None
) -> None:
    """Take the follow-up's next step; *outcome* is how its turn ended, given in step `waiting` only."""
    match follow_up.kind:
        case "review":
            await _advance_review(pool, thread_id, follow_up)
        case "fix":
            await _advance_fix(pool, thread_id, follow_up, outcome)
        case "continue":
            await _advance_planned_turn(pool, thread_id, follow_up)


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
    # The target may have moved during the review: this turn is the agent's next step, so it is told here. Synced before the
    # step `telling`, which counts as possibly told after a restart: the sync can take long and tells the agent nothing.
    conflict = await _merge_target_in(pool, thread_id, workspace)
    if not await thread_workspaces.move_follow_up(pool, thread_id, "reviewing", "telling"):
        if conflict is not None:
            await thread_workspaces.untell_conflict(pool, thread_id)
        return
    # Read again: a hold set or lifted until the step `telling` decides what the text says about the merge.
    follow_up = (await asyncio.to_thread(thread_workspaces.pending_follow_ups, pool)).get(thread_id, follow_up)
    number = follow_up.attempt or 1
    try:
        is_approved = review.verdict == "approve"
        outcome: engine.InjectionOutcome = "success" if is_approved else "warning"
        text = _review_result(review, number, is_merge_called_off=follow_up.is_merge_called_off)
        if conflict is not None:
            text = f"{thread_workspaces.conflict_message(conflict)}\n\n{text}"
        turn = await engine.inject(thread_id, text, _review_summary(review, number), outcome)
    except _ENGINE_FAILURES as exc:
        if _is_undelivered(exc):
            if conflict is not None:
                await thread_workspaces.untell_conflict(pool, thread_id)
            await thread_workspaces.move_follow_up(pool, thread_id, "telling", "reviewing")
        else:
            await _leave_review_to_user(pool, thread_id, f"the agent could not be given its result: {exc}")
        return
    if is_approved and await thread_workspaces.merge_after_review(pool, thread_id, turn, follow_up):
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
            "You held the merge for the user during the review, so none follows by itself. Tell them the result, and call "
            "`review_fix_merge` again only if they still want the merge."
        )
    elif is_approved:
        way_on = (
            "The merge starts by itself once this turn ended. Before that, fix the findings that are valid and small, run the "
            "checks and commit: no further review follows. Then end your turn with one short line on what merges "
            "now. Start nothing else: you are woken once it landed, for the work left after it or for your summary to the user."
        )
    elif is_merge_called_off:
        way_on = (
            "You held the merge for the user during the review, and it stays on hold. Tell them the result, and call "
            "`review_fix_merge` again only if they still want the merge."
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
        return engine.TurnOutcome(status="failed")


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
        case "answering":  # a user's message is being sent: `resume_merge` has it wait for that turn
            return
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
        if follow_up.after_merge is not None:  # the agent ended its turn counting on being woken
            detail = "" if landing is None or landing.detail is None else f"\n\n{landing.detail}"
            await thread_workspaces.tell(pool, thread_id, f"The merge failed, so the agent was not woken to go on.{detail}")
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
            await thread_workspaces.untell_conflict(pool, thread_id)
        await _give_up_fix(pool, thread_id, f"The agent could not be asked to fix the failed merge: {exc}")
        return
    await thread_workspaces.move_follow_up(pool, thread_id, "asking", "waiting", turn=turn)


async def _advance_planned_turn(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """Wake the agent of a landed thread: in a fresh worktree when it asked for one, else for its report."""
    if follow_up.step == "telling":  # its worker died: the agent may have been woken, so it is not woken again
        await _leave_planned_turn_to_user(pool, thread_id, "waking it was interrupted.")
        return
    try:
        thread = await engine.get_thread(thread_id)
        await engine.require_move(thread_id)
    except engine.EngineUnavailable as exc:  # nothing was opened yet, so waiting for the engine costs nothing
        log.warning("Thread %s is not woken after its merge yet: %s", thread_id, exc)
        return
    except _ENGINE_FAILURES as exc:
        await _leave_planned_turn_to_user(pool, thread_id, str(exc))
        return
    if thread.archived:
        await thread_workspaces.end_follow_up(pool, thread_id)
        return
    if thread.status not in engine.TURN_STARTING_STATUSES:
        return
    wake = _wake_for_plan if follow_up.new_worktree else _wake_for_report
    try:
        await wake(pool, thread_id, follow_up)
    except (WorkspaceEnded, PreviewError, UpstreamContractError, *_ENGINE_FAILURES, *_FACTORY_FAILURES) as exc:
        used_tries = (follow_up.attempt or 0) + _tries_used_by(exc)
        if used_tries < MAX_WAKE_TRIES:
            log.warning("Thread %s is not woken after its merge yet: %s", thread_id, exc)
            await thread_workspaces.move_follow_up(pool, thread_id, "landed", "landed", attempt=used_tries)
        else:
            await _leave_planned_turn_to_user(pool, thread_id, str(exc))
    except Exception as exc:  # each further round would open another worktree
        log.exception("Waking thread %s after its merge failed", thread_id)
        await _leave_planned_turn_to_user(pool, thread_id, str(exc))


def _tries_used_by(exc: Exception) -> int:
    """How many of the `MAX_WAKE_TRIES` the failure uses up: all when trying again cannot help."""
    if isinstance(exc, _NotInRepositoryYet) or getattr(exc, "code", None) == _FACTORY_BUSY:
        return 1
    # genai-host restarting under the move, for one: the workspace opened for it was released, and the next try opens another.
    return MOVE_FAILURE_TRIES if isinstance(exc, engine.EngineUnavailable) else MAX_WAKE_TRIES


async def _wake_for_plan(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    # Before the step `telling`, which is never repeated: opening can take long, and doing it again finds it done.
    workspace = await thread_workspaces.workspace_for_turn(pool, thread_id)
    if workspace is None:
        return
    text = f"{thread_workspaces.continuation_message(workspace)}\n\n{PLANNED_TURN}\n\n{follow_up.after_merge}"
    if await _wake(pool, thread_id, text, "Merged, going on with the planned work"):
        await thread_workspaces.mark_continuation_told(pool, thread_id, workspace)


async def _wake_for_report(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """The report changes no files, so it runs in the repository's folder and takes no slot."""
    workspace = await thread_workspaces.workspace_of(pool, thread_id)
    if workspace is None or workspace.state != "landed":  # a message of the user moved the session on
        await thread_workspaces.end_follow_up(pool, thread_id)
        return
    async with thread_workspaces.continuation_lock(pool, thread_id) as is_locked:
        # Reading the landed workspace moved the thread out of its slot; when that failed a next round tries again.
        if not is_locked or (await engine.get_thread(thread_id)).cwd != workspace.repo:
            raise _NotInRepositoryYet
        await thread_workspaces.drop_context_file(pool, thread_id, workspace)
        text = REPORT_TURN.format(target=workspace.target)
        if follow_up.after_merge:
            text = f"{NOTED_TURN.format(target=workspace.target)}\n\n{follow_up.after_merge}"
        await _wake(pool, thread_id, text, "Merged, a summary is requested")


async def _wake(pool: ConnectionPool, thread_id: str, text: str, summary: str) -> bool:
    """Start the turn after the landing; False when the agent was not reached or the user's message took its place."""
    if not await thread_workspaces.move_follow_up(pool, thread_id, "landed", "telling"):
        return False
    try:
        await engine.inject(thread_id, text, summary, "success")
    except _ENGINE_FAILURES as exc:
        if _is_undelivered(exc):
            await thread_workspaces.move_follow_up(pool, thread_id, "telling", "landed")
        else:
            await _leave_planned_turn_to_user(pool, thread_id, str(exc))
        return False
    await thread_workspaces.end_follow_up(pool, thread_id)
    return True


async def _leave_planned_turn_to_user(pool: ConnectionPool, thread_id: str, why: str) -> None:
    if not await thread_workspaces.drop_planned_turn(pool, thread_id):  # a message of the user took its place
        return
    text = f"The merge is done, but the agent could not be woken after it: {why}\n\nSend a message to continue."
    await thread_workspaces.tell(pool, thread_id, text)


async def _merge_target_in(
    pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace
) -> WorkspaceConflict | None:
    """Sync the idle thread's worktree so that it holds the conflict's markers; a failure is only logged."""
    try:
        if await _is_idle(thread_id):
            return await thread_workspaces.conflict_to_tell(pool, thread_id, workspace)
    except (*_ENGINE_FAILURES, *_FACTORY_FAILURES) as exc:
        log.warning("The target of thread %s's workspace was not merged in: %s", thread_id, exc)
    return None


async def _act_on_turn_end(
    pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp, outcome: engine.TurnOutcome
) -> None:
    """Land once the turn that fixed or scheduled the merge completed and the thread is idle; any other end calls it off.

    The turns that ran since count too: a queued message's may have been stopped halfway, and its work would land.
    """
    if outcome.status == "completed":
        if not await _is_idle(thread_id) or await engine.pending_messages(thread_id):
            return
        latest_outcome = await _latest_outcome(thread_id, follow_up, outcome)
        if latest_outcome is None:
            return
        outcome = latest_outcome
    if outcome.status != "completed" and follow_up.is_scheduled_merge:
        await thread_workspaces.tell(pool, thread_id, f"The merge was called off: the agent's turn ended {outcome.status}.")
        await thread_workspaces.end_follow_up(pool, thread_id)
        return
    if outcome.status != "completed":
        why = f"The agent's fix of the failed merge ended {outcome.status}, so the merge is not tried again."
        await _give_up_fix(pool, thread_id, why)
        return
    await _start_landing(pool, thread_id, follow_up)


async def _latest_outcome(
    thread_id: str, follow_up: PendingFollowUp, outcome: engine.TurnOutcome
) -> engine.TurnOutcome | None:
    """How the thread's latest turn ended, *outcome* when that is the one waited for; None while one runs again."""
    latest_turn = await engine.latest_turn(thread_id)
    if latest_turn == follow_up.turn:
        return outcome
    try:
        return await engine.turn_outcome(thread_id, latest_turn)
    except engine.ThreadNotFound:  # an entry that no turn made, e.g. a compaction of the idle thread
        return outcome


async def _start_landing(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """Start the landing unless a message had it wait for another turn since; the user is told when the factory refuses it."""
    if not await thread_workspaces.move_follow_up(pool, thread_id, "waiting", "starting", waited_for=follow_up.turn):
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


# By repository and target branch: the tip last reported to the factory.
ReportedTips = dict[tuple[str, str], str]


async def follow_targets(pool: ConnectionPool, is_foreign_thread: IsForeignThread, reported: ReportedTips) -> None:
    """One round over the open workspaces of this backend's threads."""
    open_workspaces = await asyncio.to_thread(thread_workspaces.resting_workspaces, pool)
    own = [workspace for workspace in open_workspaces if not is_foreign_thread(workspace.opener)]
    await report_moved_targets(own, reported)
    await tell_conflicts(pool, own)


async def report_moved_targets(workspaces: list[RestingWorkspace], reported: ReportedTips) -> None:
    """Report each target whose tip is not the last reported one; one that fails is tried again in the next round."""
    for repo, target in sorted({(workspace.repo, workspace.target) for workspace in workspaces}):
        ref = f"refs/heads/{target}"
        if not await asyncio.to_thread(git_ok, Path(repo), "rev-parse", "--verify", "--quiet", ref):
            continue
        tip = (await asyncio.to_thread(git_text, Path(repo), "rev-parse", ref)).strip()
        if reported.get((repo, target)) == tip:
            continue
        try:
            await factory_cli.factory_call("workspaces.targetMoved", {"repo": repo, "target": target})
        except _FACTORY_FAILURES as exc:
            log.warning("The move of %s in %s was not reported: %s", target, repo, exc)
        else:
            reported[repo, target] = tip


async def tell_conflicts(pool: ConnectionPool, workspaces: list[RestingWorkspace]) -> None:
    """Have each idle agent resolve the conflict the factory recorded; a failure leaves the others alone."""
    for workspace in workspaces:
        try:
            await _follow_conflict(pool, workspace)
        except (*_UNREADABLE_WORKSPACE, *_ENGINE_FAILURES) as exc:
            log.warning("The conflict of thread %s was not told: %s", workspace.opener, exc)


async def _follow_conflict(pool: ConnectionPool, workspace: RestingWorkspace) -> None:
    try:
        view = await thread_workspaces.factory_view(workspace.workspace_id)
    except FactoryCallError as exc:
        if exc.code != thread_workspaces.UNKNOWN_WORKSPACE:
            raise
        return
    if view["state"] not in thread_workspaces.LANDABLE_STATES:
        return
    if view["conflict"] is None:
        await thread_workspaces.untell_conflict(pool, workspace.opener)
        return
    await _tell_conflict(pool, workspace, view["conflict"])


async def _tell_conflict(pool: ConnectionPool, workspace: RestingWorkspace, recorded: JsonValue) -> None:
    async with thread_workspaces.folder_lock(pool, workspace.workspace_id) as is_locked:
        if not is_locked or not all([await _is_idle(thread_id) for thread_id in workspace.thread_ids]):
            return
        conflict = await thread_workspaces.untold_conflict(pool, workspace.opener, recorded)
        if conflict is None:
            return
        text = f"{thread_workspaces.conflict_message(conflict)}\n\n{CONFLICT_ONLY}"
        try:
            await engine.inject(workspace.opener, text, f"Conflict with {conflict.target}, a fix is requested", "warning")
        except _ENGINE_FAILURES as exc:
            # After any other failure the agent may have the text: telling it again would cost a second turn.
            if _is_undelivered(exc):
                await thread_workspaces.untell_conflict(pool, workspace.opener)
            raise


async def _follow_targets_forever(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None:
    reported: ReportedTips = {}
    while True:
        try:
            await follow_targets(pool, is_foreign_thread, reported)
        except Exception:
            log.exception("Following the workspaces' target branches failed")
        await asyncio.sleep(FOLLOW_SECONDS)


async def park_unused(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None:
    """Give back the slot of every workspace of this backend's threads that nobody uses; a failure leaves the others alone."""
    for workspace in await asyncio.to_thread(thread_workspaces.resting_workspaces, pool):
        if is_foreign_thread(workspace.opener):
            continue
        try:
            await _park_if_unused(pool, workspace)
        except (*_ENGINE_FAILURES, *_FACTORY_FAILURES) as exc:
            log.warning("The workspace of thread %s was not parked: %s", workspace.opener, exc)


async def _park_if_unused(pool: ConnectionPool, resting: RestingWorkspace) -> None:
    # Under the folder's lock no message starts a turn in it.
    async with thread_workspaces.folder_lock(pool, resting.workspace_id) as is_locked:
        if not is_locked or not all([await _is_unused(thread_id) for thread_id in resting.thread_ids]):
            return
        workspace = await thread_workspaces.workspace_of(pool, resting.opener)
        if workspace is None or workspace.path is None or workspace.state != "open" or workspace.follow_up is not None:
            return
        if not await asyncio.to_thread(_has_process_in, Path(workspace.path)):
            await thread_workspaces.park(pool, resting)


async def _is_unused(thread_id: str) -> bool:
    thread = await engine.get_thread(thread_id)
    is_idle = thread.status in engine.TURN_STARTING_STATUSES
    return is_idle and datetime.now(UTC) - datetime.fromisoformat(thread.updated_at) > PARK_AFTER


def _has_process_in(folder: Path) -> bool:
    """Whether a process works in *folder* or below: a server or a build the agent or the user left running."""
    for process in Path("/proc").glob("[0-9]*"):
        try:
            cwd = (process / "cwd").readlink()
        except OSError:  # ended meanwhile, or another user's
            continue
        if cwd.is_relative_to(folder):
            return True
    return False


async def _park_unused_forever(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None:
    while True:
        await asyncio.sleep(PARK_SECONDS)
        try:
            await park_unused(pool, is_foreign_thread)
        except Exception:
            log.exception("Parking unused workspaces failed")


async def _advance_quietly(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None:
    try:
        await advance(pool, is_foreign_thread)
    except psycopg.OperationalError as exc:  # the database is down: every round fails until it is back
        log.warning("The pending workspace follow-ups were not read: %s", exc)
    except Exception:
        log.exception("Advancing the workspace follow-ups failed")


async def _advance_forever(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None:
    async with asyncio.TaskGroup() as rounds:
        rounds.create_task(_follow_targets_forever(pool, is_foreign_thread))
        rounds.create_task(_park_unused_forever(pool, is_foreign_thread))
        while True:
            rounds.create_task(_advance_quietly(pool, is_foreign_thread))
            await asyncio.sleep(POLL_SECONDS)


_driver: asyncio.Task[None] | None = None


def start(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None:
    """Advance the pending follow-ups, follow the target branches and park unused workspaces in the background, for the backend's
    lifetime."""
    global _driver
    _driver = asyncio.create_task(_advance_forever(pool, is_foreign_thread), name="workspace-follow-ups")


async def stop() -> None:
    global _driver
    if _driver:
        _driver.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _driver
        _driver = None
