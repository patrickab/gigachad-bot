"""Carries on by itself what a review, merge or worktree request started, until it is done or left to the user.

- Hands a review's result, a failed merge or a conflict to the thread's agent
- A rejection the reviewer did not accept is put to the user before the next review
- Starts a scheduled merge once the worktree is idle, and wakes the agent after it
- Tells the user once when a step keeps failing, and goes on trying it
- Keeps the open workspaces up with their target branches and parks unused ones
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Literal

import psycopg

from lib.factory_client import factory_workspaces
from lib.factory_client.factory_cli import FactoryCallError, FactoryCliMissing
from lib.factory_client.factory_workspaces import LANDABLE_STATES, SEVERITIES, FactoryBusy, UnknownToFactory
from lib.foundation import background
from lib.foundation.git import git_ok, git_text
from lib.foundation.git_worktree import LANDED_HISTORY_MERGE
from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed
from lib.previews.preview_runtime import PreviewError
from lib.threads import engine, spare_threads, thread_workspaces, workspace_follow_up_store, workspace_reviews
from lib.threads.own_threads import is_foreign_thread
from lib.threads.thread_workspaces import MAX_REVIEWS, SessionBusy, WorkspaceEnded
from lib.threads.workspace_follow_up_store import PendingMerge, PendingReview, PendingWake, WorktreeRequest

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from lib.factory_client.factory_workspaces import WorkspaceConflict, WorkspaceLanding, WorkspaceReview
    from lib.factory_client.generated_models import RecordedConflict
    from lib.threads.thread_workspaces import TurnPlace
    from lib.threads.workspace_follow_up_store import PendingFollowUp, RestingWorkspace, WakeColumn

log = logging.getLogger(__name__)

POLL_SECONDS = 2
MAX_RETRY_SECONDS = 60
STUCK_AFTER_FAILURES = 8  # about four minutes: a restart of the engine or the factory is no news
STUCK_RETRY_SECONDS = 300
FOLLOW_SECONDS = 30
PARK_SECONDS = 600
PARK_AFTER = timedelta(hours=1)
MAX_WAKE_TRIES = 15  # the factory reports a landing before it frees the landed workspace's slot
MOVE_FAILURE_TRIES = 5  # used up by one try that opened a real worktree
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
    "review findings left open. Write it from what you know and start no other work. Your worktree is gone and you are in the "
    "repository's main checkout, which you can read but not change. When the user asks for a change later, call "
    "`request_worktree` with the task."
)
NOTED_TURN = (
    "The user did not write: your work landed on `{target}`. Your worktree is gone and you are in the repository's main "
    "checkout, which you can read but not change. Do now what your notes below ask for as far as it needs no change there, then "
    "report to the user with a concise summary: the outcome first, then what is left or needs their decision. For a change the "
    "notes ask for, call `request_worktree` with the task last. Your notes for after the merge:"
)
REQUESTED_TURN = "The user did not write: this is the worktree you asked for. Go on with your task now:"
# Refusals that come before the engine takes anything.
_UNDELIVERED_CODES = frozenset({"conflict", "client_outdated"})
FIX_REQUEST = (
    "Merging this workspace failed. Fix the cause and commit the fix; the merge starts again by itself once you are done. "
    "What failed:"
)
CONFLICT_HINT = (
    "Files with conflict markers are ready to resolve. If there are none, commit your work, run `{merge} {target}` in this "
    "worktree and resolve what it reports."
)
MESSAGE_INTERRUPTED = (
    "The merge was called off: the app stopped while it sent or took back a message of yours. Check whether that message is in "
    "the session, then start the merge again."
)
_ENGINE_FAILURES = (engine.EngineRejected, engine.EngineUnavailable, engine.EngineBadResponse, engine.ThreadNotFound)
# With `_UNDELIVERED_CODES`, the only failures that prove the engine did not take the text.
_UNDELIVERED = (engine.EngineUnreached, engine.EngineOutdated)
# The engine may have taken the text or not.
_UNANSWERED = (engine.EngineUnavailable, engine.EngineBadResponse)
_FACTORY_FAILURES = (FactoryCallError, FactoryCliMissing)
_UNREADABLE_WORKSPACE = (*_FACTORY_FAILURES, UpstreamContractError, UpstreamRequestFailed)


def _is_undelivered(exc: Exception) -> bool:
    return isinstance(exc, _UNDELIVERED) or getattr(exc, "code", None) in _UNDELIVERED_CODES


@dataclass(frozen=True)
class _Wake:
    """A turn the backend starts for work the agent left itself."""

    column: WakeColumn
    ready_step: Literal["landed", "waiting"]
    used_tries: int
    is_in_worktree: bool  # else the turn reads the main checkout
    text: str
    task: str
    summary: str
    failure: str


def _planned_wake(planned: PendingWake) -> _Wake:
    is_report = not planned.wakes_in_new_worktree
    report_text = NOTED_TURN if planned.wake_notes else REPORT_TURN
    return _Wake(
        column="follow_up",
        ready_step="landed",
        used_tries=planned.used_tries or 0,
        is_in_worktree=planned.wakes_in_new_worktree,
        text=report_text if is_report else PLANNED_TURN,
        task=planned.wake_notes or "",
        summary="Merged, a summary is requested" if is_report else "Merged, going on with the planned work",
        failure="The merge is done, but the agent could not be woken after it",
    )


def _requested_wake(request: WorktreeRequest) -> _Wake:
    return _Wake(
        column="worktree_request",
        ready_step="waiting",
        used_tries=request.used_tries or 0,
        is_in_worktree=True,
        text=REQUESTED_TURN,
        task=request.task,
        summary="Worktree ready, going on with the requested change",
        failure="The agent asked for a worktree, but could not be woken there",
    )


@dataclass(frozen=True)
class _FailedStep:
    pending: PendingFollowUp | WorktreeRequest
    failure_count: int
    pause_seconds: float
    retry_at: float  # on the monotonic clock
    is_told: bool


_failed_steps: dict[str, _FailedStep] = {}  # by thread, of this worker only


async def advance(pool: ConnectionPool) -> None:
    """Take the next step of every pending follow-up and due worktree request, but for those another round is at."""
    pending = await asyncio.to_thread(_pending_by_thread, pool)
    for thread_id in _failed_steps.keys() - pending.keys():
        del _failed_steps[thread_id]
    own_thread_ids = [thread_id for thread_id in pending if not is_foreign_thread(thread_id)]
    await asyncio.gather(*(_advance_thread(pool, thread_id, pending[thread_id]) for thread_id in own_thread_ids))


def _pending_by_thread(pool: ConnectionPool) -> dict[str, PendingFollowUp | WorktreeRequest]:
    # A thread's follow-up comes before its request.
    return workspace_follow_up_store.due_worktree_requests(pool) | workspace_follow_up_store.pending_follow_ups(pool)


async def _advance_thread(pool: ConnectionPool, thread_id: str, pending: PendingFollowUp | WorktreeRequest) -> None:
    failed = _failed_steps.get(thread_id)
    if failed and failed.pending != pending:
        failed = None
    if failed and time.monotonic() < failed.retry_at:
        return
    try:
        turn_outcome = None
        if isinstance(pending, PendingMerge) and pending.step == "waiting":
            turn_outcome = await _turn_outcome(thread_id, pending)
            if turn_outcome is None:
                await _forget_failures(pool, thread_id)
                return
        async with workspace_follow_up_store.follow_up_lock(pool, thread_id) as is_locked:
            if not is_locked:
                return
            # Read again: another round may have moved it on before this one got the lock.
            pending_now = await asyncio.to_thread(_pending_by_thread, pool)
            if pending_now.get(thread_id) != pending:
                return
            await _take_step(pool, thread_id, pending, turn_outcome)
            await _forget_failures(pool, thread_id)
    except Exception as exc:
        failed_again = _next_failure(pending, failed)
        _failed_steps[thread_id] = failed_again
        message = "The workspace follow-up of thread %s failed, next try in %s s: %r"
        log.error(message, thread_id, failed_again.pause_seconds, exc, exc_info=failed is None)
        if failed_again.failure_count >= STUCK_AFTER_FAILURES and not failed_again.is_told:
            await _tell_stuck_step(pool, thread_id, failed_again, exc)


async def _forget_failures(pool: ConnectionPool, thread_id: str) -> None:
    await asyncio.to_thread(workspace_follow_up_store.clear_stuck_step_told, pool, thread_id)
    _failed_steps.pop(thread_id, None)


def _next_failure(pending: PendingFollowUp | WorktreeRequest, failed: _FailedStep | None) -> _FailedStep:
    failure_count = failed.failure_count + 1 if failed else 1
    growing_pause = min(2 * (failed.pause_seconds if failed else POLL_SECONDS), MAX_RETRY_SECONDS)
    pause_seconds = STUCK_RETRY_SECONDS if failure_count >= STUCK_AFTER_FAILURES else growing_pause
    return _FailedStep(
        pending=pending,
        failure_count=failure_count,
        pause_seconds=pause_seconds,
        retry_at=time.monotonic() + pause_seconds,
        is_told=failed is not None and failed.is_told,
    )


async def _tell_stuck_step(pool: ConnectionPool, thread_id: str, failed: _FailedStep, exc: Exception) -> None:
    """Tell the user unless another worker did; when that fails or another holds the lock, the next failure tells."""
    text = (
        f"{_stuck_work(failed.pending)} is stuck: its next step failed {failed.failure_count} times in a row. It is tried again "
        f"by itself every {STUCK_RETRY_SECONDS // 60} minutes. The last error:\n\n{exc or repr(exc)}"
    )
    try:
        async with workspace_follow_up_store.follow_up_lock(pool, thread_id) as is_locked:
            if not is_locked:
                return
            # Read again: it may have been called off or moved on while the step failed.
            pending_now = await asyncio.to_thread(_pending_by_thread, pool)
            if pending_now.get(thread_id) != failed.pending:
                return
            if not await asyncio.to_thread(workspace_follow_up_store.is_stuck_step_told, pool, thread_id, failed.pending):
                await thread_workspaces.tell(pool, thread_id, text)
                await asyncio.to_thread(workspace_follow_up_store.store_stuck_step_told, pool, thread_id, failed.pending)
    except psycopg.Error as tell_error:
        log.error("Thread %s could not be told that its follow-up is stuck: %r", thread_id, tell_error)
        return
    _failed_steps[thread_id] = replace(failed, is_told=True)


def _stuck_work(pending: PendingFollowUp | WorktreeRequest) -> str:
    match pending:
        case PendingReview():
            return "The review"
        case PendingMerge():
            return "The merge"
        case PendingWake():
            return "Waking the agent after the merge"
        case WorktreeRequest():
            return "Opening the worktree the agent asked for"


async def _take_step(
    pool: ConnectionPool,
    thread_id: str,
    pending: PendingFollowUp | WorktreeRequest,
    turn_outcome: engine.TurnOutcome | None,
) -> None:
    match pending:
        case PendingReview():
            await _advance_review(pool, thread_id, pending)
        case PendingMerge():
            await _advance_merge(pool, thread_id, pending, turn_outcome)
        case PendingWake():
            await _advance_wake(pool, thread_id, _planned_wake(pending), pending.step)
        case WorktreeRequest():
            await _advance_wake(pool, thread_id, _requested_wake(pending), pending.step)


async def _advance_review(pool: ConnectionPool, thread_id: str, pending: PendingReview) -> None:
    match pending.step:
        case "starting":
            await _settle_interrupted_start(pool, thread_id, pending)
        case "reviewing" | "telling":  # `telling`: an earlier try may have reached the agent, or its worker died
            await _act_on_review_end(pool, thread_id, pending)


async def _act_on_review_end(pool: ConnectionPool, thread_id: str, pending: PendingReview) -> None:
    workspace = await thread_workspaces.reconciled_workspace_of(pool, thread_id)
    # Reading an ended workspace already ended its follow-up.
    if workspace is None or workspace.is_ended or workspace.state == "reviewing":
        return
    review = workspace.review
    is_done = review is not None and review.state == "done"
    await asyncio.to_thread(workspace_reviews.record_end, pool, workspace.id, review if is_done else None)
    if review is None or not is_done:
        await workspace_follow_up_store.end_follow_up(pool, thread_id)
        return
    async with thread_workspaces.worktree_for_agent(pool, thread_id, workspace) as place:
        if place is not None and not place.is_running:
            await _hand_over_review(pool, thread_id, pending, place, review)
    if place is not None and place.is_running:
        # Outside the lock: the engine answers once the turn read the result, and the user's messages must get through till then.
        await _hand_over_review(pool, thread_id, pending, place, review)


async def _hand_over_review(
    pool: ConnectionPool, thread_id: str, pending: PendingReview, place: TurnPlace, review: WorkspaceReview
) -> None:
    """Give the agent the result, then schedule the merge it approved. An unanswered try raises and stays in `telling`."""
    step_before = pending.step
    disputed_ids = await asyncio.to_thread(workspace_reviews.disputed_ids, pool, place.workspace.id)
    is_retry = step_before == "telling"
    # Read before the retry's sync marks its own conflict: these the earlier try may have carried.
    told_files_before = await thread_workspaces.told_conflict_files(pool, thread_id)
    # Before the step `telling`, from which on a hold is not lifted: the sync can take long.
    conflict = await _conflict_for_result(pool, thread_id, place, is_retry=is_retry)
    if not await workspace_follow_up_store.move_follow_up(pool, thread_id, step_before, "telling"):
        if conflict is not None:
            await thread_workspaces.untell_conflict(pool, thread_id)
        return
    # Read again: a hold set or lifted until the step `telling` decides what the text says about the merge.
    pending_now = (await asyncio.to_thread(workspace_follow_up_store.pending_follow_ups, pool)).get(thread_id)
    if isinstance(pending_now, PendingReview):
        pending = pending_now
    number = pending.review_number
    # The engine drops a retry's text when it holds the earlier try's, which may not have named these files.
    is_conflict_maybe_unread = is_retry and conflict is not None and not told_files_before.issuperset(conflict.files)
    try:
        is_approved = review.verdict == "approve"
        outcome: engine.InjectionOutcome = "success" if is_approved else "warning"
        if review.failure is None:
            text = _review_result(review, number, disputed_ids, is_merge_called_off=pending.is_merge_called_off)
        else:
            text = _review_failure(review.failure, number, is_merge_called_off=pending.is_merge_called_off)
        if conflict is not None:
            text = f"{thread_workspaces.conflict_message(conflict)}\n\n{text}"
        key = f"review-result:{place.workspace.id}:{pending.request_id}"
        async with thread_workspaces.with_folder_note(pool, thread_id, place, text) as noted_text:
            turn = await engine.inject(thread_id, noted_text, _review_summary(review, number), outcome, key=key)
    except _ENGINE_FAILURES as exc:
        if _is_undelivered(exc):
            if conflict is not None:
                await thread_workspaces.untell_conflict(pool, thread_id)
            # An earlier try may have reached the agent: then the step stays `telling`.
            await workspace_follow_up_store.move_follow_up(pool, thread_id, "telling", step_before)
        elif isinstance(exc, _UNANSWERED):
            if is_conflict_maybe_unread:
                await thread_workspaces.untell_conflict(pool, thread_id)
            raise
        else:
            await _leave_review_to_user(pool, thread_id, f"the agent could not be given its result: {exc}")
        return
    if is_conflict_maybe_unread:
        await thread_workspaces.untell_conflict(pool, thread_id)
    if is_approved and await thread_workspaces.merge_after_review(pool, thread_id, turn, pending):
        return
    await workspace_follow_up_store.end_follow_up(pool, thread_id)


async def _conflict_for_result(
    pool: ConnectionPool, thread_id: str, place: TurnPlace, *, is_retry: bool
) -> WorkspaceConflict | None:
    """The conflict that belongs into the review's result; a retry repeats the earlier try's, which the agent may not have."""
    if is_retry and place.is_running:
        return place.workspace.conflict
    if is_retry:
        await thread_workspaces.untell_conflict(pool, thread_id)
    return await _merge_target_in(pool, thread_id, place)


def _review_summary(review: WorkspaceReview, number: int) -> str:
    """The user's line: the verdict and how many findings of each severity, or that the review failed."""
    if review.failure is not None:
        return f"Review {number} of {MAX_REVIEWS} failed"
    severities = [finding.severity for finding in review.findings]
    counts = [f"{severities.count(severity)} {severity}" for severity in SEVERITIES if severity in severities]
    verdict = "approved" if review.verdict == "approve" else "changes requested"
    return ", ".join([f"Review {number} of {MAX_REVIEWS}: {verdict}", *counts])


def _review_result(review: WorkspaceReview, number: int, disputed_ids: list[str], *, is_merge_called_off: bool) -> str:
    """The agent's text: the verdict, every finding whole with its id, and what to do next.

    The user decides on those of *disputed_ids*, whose rejection the reviewer did not accept.
    """
    findings = _listed_findings(review)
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
            "checks and commit: no further review follows. With findings, call `report_fixes` then, also when you rejected all. "
            "Then end your turn with one short line on what merges now. "
            "Start nothing else: you are woken once it landed, for the work left after it or for your summary to the user."
        )
    elif is_merge_called_off:
        way_on = (
            "You held the merge for the user during the review, and it stays on hold. Tell them the result, and call "
            "`review_fix_merge` again only if they still want the merge."
        )
    elif number < MAX_REVIEWS and disputed_ids:
        way_on = (
            "Check each other finding against the code, fix the valid ones, run the checks and commit. Then ask the user and end "
            "your turn. Once they decided, fix what they want fixed, commit, report as above, and call `review_fix_merge` again."
        )
    elif number < MAX_REVIEWS:
        way_on = (
            "Check each finding against the code. Fix the valid ones, run the checks, commit, answer every finding by its id with "
            "`report_fixes`, and call `review_fix_merge` again: the reviewer is given your answers with their reasons. "
            "Ask the user instead when a finding "
            "needs their decision or their last message objects to going on."
        )
    else:
        way_on = "Change nothing and do not merge: tell the user what stays open and what you recommend, and let them decide."
    if disputed_ids:
        way_on = f"{_dispute_request(disputed_ids)}\n\n{way_on}"
    return f"Review {number} of {MAX_REVIEWS} ended: {verdict}\n\n{findings}\n\n{way_on}"


def _listed_findings(review: WorkspaceReview) -> str:
    if not review.findings:
        return "No findings."
    reasons_kept_open = {earlier.finding: earlier.reason for earlier in review.earlier if not earlier.is_settled}
    entries = []
    for finding in review.findings:
        reason = reasons_kept_open.get(finding.id)
        kept_open = f"\nStill open from an earlier review, because: {reason}" if reason else ""
        entries.append(f"- [{finding.id}] {finding.text}{kept_open}")
    return "\n".join(["Findings, each with its id in brackets:", *entries])


def _dispute_request(disputed_ids: list[str]) -> str:
    """What the agent has to do before a further review can start."""
    listed = ", ".join(f"[{finding_id}]" for finding_id in disputed_ids)
    return (
        f"The reviewer did not accept that you rejected {listed}: the user decides. Ask them for each whether it has to be fixed, "
        "with your reason and the reviewer's in short. Start no further review until you reported their decision in "
        "`user_rulings` of `report_fixes`, together with your answer to every finding: until then it is refused."
    )


def _review_failure(failure: str, number: int, *, is_merge_called_off: bool) -> str:
    """The agent's text after a review that judged nothing: why, and who starts it again."""
    if is_merge_called_off:
        way_on = (
            "You held the merge for the user during the review, and it stays on hold. Tell them that the review failed and why, "
            "and call `review_fix_merge` again only if they still want the merge."
        )
    elif number < MAX_REVIEWS:
        way_on = (
            "There is nothing to fix or to report. Call `review_fix_merge` again with the same brief, unless the user's last "
            "message objects to going on: then ask them."
        )
    else:
        way_on = "Change nothing and do not merge: tell the user that the review failed and why, and let them decide."
    return f"Review {number} of {MAX_REVIEWS} failed, so nothing was judged. Why:\n\n{failure}\n\n{way_on}"


async def _leave_review_to_user(pool: ConnectionPool, thread_id: str, why: str) -> None:
    await thread_workspaces.tell(pool, thread_id, f"The review ended, but {why}. The workspace menu shows its findings.")
    await workspace_follow_up_store.end_follow_up(pool, thread_id)


async def _settle_interrupted_start(pool: ConnectionPool, thread_id: str, pending: PendingReview | PendingMerge) -> None:
    """Go on with a review or landing whose worker died starting it if it runs; else end it and tell the user."""
    job: Literal["reviewing", "landing"] = "reviewing" if isinstance(pending, PendingReview) else "landing"
    workspace = await thread_workspaces.reconciled_workspace_of(pool, thread_id)
    if workspace is None or workspace.is_ended:
        return
    if workspace.state == job:
        if job == "reviewing":
            await asyncio.to_thread(workspace_reviews.ensure_started, pool, workspace.id, thread_id)
            await workspace_follow_up_store.drop_failed_merge_plan(pool, thread_id)
        await workspace_follow_up_store.move_follow_up(pool, thread_id, "starting", job)
        return
    if isinstance(pending, PendingMerge):
        await _end_failed_merge(pool, thread_id, pending, "The merge was interrupted while it started. Start it again.")
        return
    await asyncio.to_thread(workspace_reviews.record_end, pool, workspace.id, None)
    await thread_workspaces.tell(pool, thread_id, "The review was interrupted while it started. Start it again.")
    await workspace_follow_up_store.end_follow_up(pool, thread_id)


async def _turn_outcome(thread_id: str, merge: PendingMerge) -> engine.TurnOutcome | None:
    """How the turn the merge waits for ended, `completed` when it waits for none; None while it runs."""
    if merge.turn is None:
        return engine.TurnOutcome(status="completed")
    try:
        return await engine.turn_outcome(thread_id, merge.turn)
    except engine.EngineUnavailable:
        raise
    except _ENGINE_FAILURES as exc:
        log.warning("The turn a merge of thread %s waits for cannot be read: %s", thread_id, exc)
        return engine.TurnOutcome(status="failed")


async def _advance_merge(
    pool: ConnectionPool, thread_id: str, merge: PendingMerge, turn_outcome: engine.TurnOutcome | None
) -> None:
    match merge.step:
        case "starting":
            await _settle_interrupted_start(pool, thread_id, merge)
        case "landing":
            await _act_on_landing_end(pool, thread_id, merge)
        case "asking":  # its worker died: the agent may have the message, so it is not sent again
            why = "Asking the agent for a fix was interrupted, so the merge is not tried again."
            await _give_up_merge(pool, thread_id, merge, why)
        case "answering":
            await _settle_interrupted_message(pool, thread_id, merge)
        case "waiting" if turn_outcome is not None:
            await _act_on_turn_end(pool, thread_id, merge, turn_outcome)


async def _settle_interrupted_message(pool: ConnectionPool, thread_id: str, merge: PendingMerge) -> None:
    """End a merge whose worker died while a message paused it."""
    async with workspace_follow_up_store.continuation_lock(pool, thread_id) as is_locked:
        if not is_locked:  # by a worker still at work, which resumes the merge
            return
        # Read again: the message may have resumed the merge before it freed the lock.
        follow_up = (await asyncio.to_thread(workspace_follow_up_store.pending_follow_ups, pool)).get(thread_id)
        if follow_up is None or follow_up.step != "answering":
            return
        await _end_failed_merge(pool, thread_id, merge, MESSAGE_INTERRUPTED)


async def _act_on_landing_end(pool: ConnectionPool, thread_id: str, merge: PendingMerge) -> None:
    workspace = await thread_workspaces.reconciled_workspace_of(pool, thread_id)
    # Reading an ended workspace already ended its follow-up.
    if workspace is None or workspace.is_ended or workspace.state == "landing":
        return
    landing = workspace.last_land
    if landing is None or not landing.is_fixable:
        if merge.wake_notes is None:
            await workspace_follow_up_store.end_follow_up(pool, thread_id)
            return
        detail = "" if landing is None or landing.detail is None else f"\n\n{landing.detail}"
        await _end_failed_merge(pool, thread_id, merge, f"The merge failed.{detail}")
    elif merge.next_fix_attempt is None:
        why = f"The merge failed again after {merge.fix_attempt} fixes by the agent."
        await _give_up_merge(pool, thread_id, merge, why)
    else:
        async with thread_workspaces.worktree_for_agent(pool, thread_id, workspace) as place:
            if place is not None:
                await _ask_for_fix(pool, thread_id, merge, place, landing)


async def _ask_for_fix(
    pool: ConnectionPool, thread_id: str, merge: PendingMerge, place: TurnPlace, landing: WorkspaceLanding
) -> None:
    fix_attempt = merge.next_fix_attempt
    if not await workspace_follow_up_store.move_follow_up(pool, thread_id, "landing", "asking", fix_attempt=fix_attempt):
        return
    text = f"{FIX_REQUEST}\n\n{landing.detail}"
    conflict = None
    if landing.reason == "conflict":
        text += f"\n\n{CONFLICT_HINT.format(merge=LANDED_HISTORY_MERGE, target=place.workspace.target)}"
        conflict = await _merge_target_in(pool, thread_id, place)
    try:
        async with thread_workspaces.with_folder_note(pool, thread_id, place, text) as noted_text:
            turn = await engine.inject(thread_id, noted_text, "Merge failed, a fix is requested", "error")
    except _ENGINE_FAILURES as exc:
        if conflict is not None:
            await thread_workspaces.untell_conflict(pool, thread_id)
        await _give_up_merge(pool, thread_id, merge, f"The agent could not be asked to fix the failed merge: {exc}")
        return
    await workspace_follow_up_store.move_follow_up(pool, thread_id, "asking", "waiting", turn=turn)


async def _advance_wake(pool: ConnectionPool, thread_id: str, wake: _Wake, step: str) -> None:
    if step == "telling":  # its worker died: the agent may have been woken, so it is not woken again
        await _leave_wake_to_user(pool, thread_id, wake, "waking it was interrupted.")
        return
    try:
        thread = await engine.get_thread(thread_id)
    except engine.EngineUnavailable:  # nothing was opened yet: a failed step, which uses up no try
        raise
    except _ENGINE_FAILURES as exc:
        await _leave_wake_to_user(pool, thread_id, wake, str(exc))
        return
    if thread.archived:
        await workspace_follow_up_store.drop_wake(pool, thread_id, wake.column)
        return
    if thread.status not in engine.TURN_STARTING_STATUSES:
        return
    try:
        await (_wake_in_worktree if wake.is_in_worktree else _wake_for_report)(pool, thread_id, wake)
    except (WorkspaceEnded, PreviewError, UpstreamContractError, *_ENGINE_FAILURES, *_FACTORY_FAILURES) as exc:
        used_tries = wake.used_tries + _tries_used_by(exc, wake)
        if used_tries < MAX_WAKE_TRIES:
            log.warning("Thread %s is not woken yet: %s", thread_id, exc)
            await workspace_follow_up_store.move_wake(pool, thread_id, wake.column, wake.ready_step, wake.ready_step, used_tries)
        else:
            await _leave_wake_to_user(pool, thread_id, wake, str(exc))
    except Exception as exc:  # each further round would open another worktree
        log.exception("Waking thread %s failed", thread_id)
        await _leave_wake_to_user(pool, thread_id, wake, str(exc))


def _tries_used_by(exc: Exception, wake: _Wake) -> int:
    if isinstance(exc, (SessionBusy, FactoryBusy)):
        return 1
    if not isinstance(exc, engine.EngineUnavailable):
        return MAX_WAKE_TRIES  # trying again cannot help
    return MOVE_FAILURE_TRIES if wake.is_in_worktree else 1


async def _wake_in_worktree(pool: ConnectionPool, thread_id: str, wake: _Wake) -> None:
    # Before the step `telling`, which is never repeated: opening can take long, and doing it again finds it done.
    async with spare_threads.place_for_turn(pool, thread_id, "work") as place:
        if place is None or place.is_reading or place.is_running:  # a turn or a merge came first: not yet
            return
        # An earlier try may have moved the agent back without reaching it.
        note = await thread_workspaces.folder_note(pool, thread_id, place)
        where = thread_workspaces.returned_message(place.workspace) if note is None else note.text
        if await _wake(pool, thread_id, f"{where}\n\n{wake.text}\n\n{wake.task}", wake):
            await thread_workspaces.mark_folder_told(pool, thread_id, place)


async def _wake_for_report(pool: ConnectionPool, thread_id: str, wake: _Wake) -> None:
    workspace = await thread_workspaces.reconciled_workspace_of(pool, thread_id)
    if workspace is None or workspace.state != "landed":  # a message of the user moved the session on
        await workspace_follow_up_store.drop_wake(pool, thread_id, wake.column)
        return
    async with spare_threads.place_for_turn(pool, thread_id, "report") as place:
        if place is None or place.is_running or not place.is_reading:
            return
        text = wake.text.format(target=place.workspace.target)
        await _wake(pool, thread_id, f"{text}\n\n{wake.task}" if wake.task else text, wake)


async def _wake(pool: ConnectionPool, thread_id: str, text: str, wake: _Wake) -> bool:
    """Whether the turn was started; not when the agent was not reached or the user's message took its place."""
    if not await workspace_follow_up_store.move_wake(pool, thread_id, wake.column, wake.ready_step, "telling", wake.used_tries):
        return False
    try:
        await engine.inject(thread_id, text, wake.summary, "success")
    except _ENGINE_FAILURES as exc:
        if _is_undelivered(exc):
            await workspace_follow_up_store.move_wake(pool, thread_id, wake.column, "telling", wake.ready_step, wake.used_tries)
        else:
            await _leave_wake_to_user(pool, thread_id, wake, str(exc))
        return False
    await workspace_follow_up_store.drop_wake(pool, thread_id, wake.column)
    return True


async def _leave_wake_to_user(pool: ConnectionPool, thread_id: str, wake: _Wake, why: str) -> None:
    if not await workspace_follow_up_store.drop_wake(pool, thread_id, wake.column):  # a message of the user took its place
        return
    await thread_workspaces.tell(pool, thread_id, f"{wake.failure}: {why}\n\nSend a message to continue.")


async def _merge_target_in(pool: ConnectionPool, thread_id: str, place: TurnPlace) -> WorkspaceConflict | None:
    """Merge the target into the idle thread's worktree; the conflict whose markers it holds now. Failures are only logged."""
    if place.is_running:
        return None
    try:
        return await thread_workspaces.conflict_to_tell(pool, thread_id, place.workspace)
    except _FACTORY_FAILURES as exc:
        log.warning("The target of thread %s's workspace was not merged in: %s", thread_id, exc)
    return None


async def _act_on_turn_end(
    pool: ConnectionPool, thread_id: str, merge: PendingMerge, outcome: engine.TurnOutcome
) -> None:
    """Land once the thread's turns completed and no session works in the worktree; a turn that ended otherwise calls it off."""
    if outcome.status == "completed":
        # Asked without the folder's lock first: a merge that waits long neither holds messages back nor reads the workspace.
        if not await thread_workspaces.are_sessions_idle(pool, thread_id):
            return
        # A queued message's turn may have been stopped halfway, and its work would land.
        latest_outcome = await _latest_outcome(thread_id, merge, outcome)
        if latest_outcome is None:
            return
        outcome = latest_outcome
    if outcome.status != "completed" and merge.awaits_first_landing:
        why = f"The merge was called off: the agent's turn ended {outcome.status}."
        await _end_failed_merge(pool, thread_id, merge, why)
        return
    if outcome.status != "completed":
        why = f"The agent's fix of the failed merge ended {outcome.status}, so the merge is not tried again."
        await _give_up_merge(pool, thread_id, merge, why)
        return
    await _start_landing(pool, thread_id, merge)


async def _latest_outcome(
    thread_id: str, merge: PendingMerge, outcome: engine.TurnOutcome
) -> engine.TurnOutcome | None:
    """How the thread's latest turn in the worktree ended, *outcome* when none came after the one the merge waits for.

    None while a message is queued or a turn runs again.
    """
    if merge.turn is None or (await engine.get_thread(thread_id)).is_read_only:
        return outcome
    if await engine.pending_messages(thread_id):
        return None
    latest_turn = await engine.latest_turn(thread_id)
    if latest_turn == merge.turn:
        return outcome
    try:
        return await engine.turn_outcome(thread_id, latest_turn)
    except engine.ThreadNotFound:  # an entry that no turn made, e.g. a compaction of the idle thread
        return outcome


async def _start_landing(pool: ConnectionPool, thread_id: str, merge: PendingMerge) -> None:
    try:
        workspace = await thread_workspaces.reconciled_workspace_of(pool, thread_id)
        # Reading an ended workspace already ended its follow-up.
        if workspace is not None and not workspace.is_ended:
            await thread_workspaces.try_landing(pool, thread_id, merge)
    except _FACTORY_FAILURES as exc:
        await _end_failed_merge(pool, thread_id, merge, f"The merge did not start: {exc}")


async def _give_up_merge(pool: ConnectionPool, thread_id: str, merge: PendingMerge, why: str) -> None:
    """End the merge and tell the user *why* and what still fails."""
    workspace = await thread_workspaces.reconciled_workspace_of(pool, thread_id)
    # Reading an ended workspace already ended its follow-up.
    if workspace is None or workspace.is_ended:
        return
    failure = "" if workspace.last_land is None else f" What fails:\n\n{workspace.last_land.detail}"
    await _end_failed_merge(pool, thread_id, merge, f"{why}{failure}")


async def _end_failed_merge(pool: ConnectionPool, thread_id: str, merge: PendingMerge, why: str) -> None:
    """Tell the user *why* the merge ended, and keep the work planned for after it for the next merge."""
    is_wake_missed = merge.wake_notes is not None  # the agent ended its turn counting on being woken
    text = f"{why}\n\nThe agent was not woken to go on." if is_wake_missed else why
    await thread_workspaces.tell(pool, thread_id, text)
    await workspace_follow_up_store.end_failed_merge(pool, thread_id)


# By repository and target branch: the tip last reported to the factory.
ReportedTips = dict[tuple[str, str], str]


async def follow_targets(pool: ConnectionPool, reported: ReportedTips) -> None:
    """Report moved target branches and have recorded conflicts resolved, for this backend's open workspaces."""
    open_workspaces = await asyncio.to_thread(workspace_follow_up_store.resting_workspaces, pool)
    own = [workspace for workspace in open_workspaces if not is_foreign_thread(workspace.opener)]
    await report_moved_targets(own, reported)
    await tell_conflicts(pool, own)


async def report_moved_targets(workspaces: list[RestingWorkspace], reported: ReportedTips) -> None:
    """Tell the factory each target whose tip is not in *reported*, and add it there unless that failed."""
    for repo, target in sorted({(workspace.repo, workspace.target) for workspace in workspaces}):
        ref = f"refs/heads/{target}"
        if not await asyncio.to_thread(git_ok, Path(repo), "rev-parse", "--verify", "--quiet", ref):
            continue
        tip = (await asyncio.to_thread(git_text, Path(repo), "rev-parse", ref)).strip()
        if reported.get((repo, target)) == tip:
            continue
        try:
            await factory_workspaces.report_moved_target(repo, target)
        except _FACTORY_FAILURES as exc:
            log.warning("The move of %s in %s was not reported: %s", target, repo, exc)
        else:
            reported[repo, target] = tip


async def tell_conflicts(pool: ConnectionPool, workspaces: list[RestingWorkspace]) -> None:
    """Have each idle agent resolve the conflict the factory recorded; failures are only logged."""
    for workspace in workspaces:
        try:
            await _follow_conflict(pool, workspace)
        except (*_UNREADABLE_WORKSPACE, *_ENGINE_FAILURES) as exc:
            log.warning("The conflict of thread %s was not told: %s", workspace.opener, exc)


async def _follow_conflict(pool: ConnectionPool, resting: RestingWorkspace) -> None:
    try:
        workspace = await factory_workspaces.get_workspace(resting.workspace_id)
    except UnknownToFactory:
        return
    if workspace.state not in LANDABLE_STATES:
        return
    if workspace.conflict is None:
        await thread_workspaces.untell_conflict(pool, resting.opener)
        return
    await _tell_conflict(pool, resting, workspace.conflict)


async def _tell_conflict(pool: ConnectionPool, workspace: RestingWorkspace, recorded: RecordedConflict) -> None:
    async with workspace_follow_up_store.folder_lock(pool, workspace.workspace_id) as is_locked:
        if not is_locked or await thread_workspaces.working_sessions(pool, workspace.workspace_id):
            return
        opened = await thread_workspaces.reconciled_workspace_of(pool, workspace.opener)
        if opened is None or opened.is_ended:
            return
        async with thread_workspaces.worktree_for_agent(pool, workspace.opener, opened) as place:
            if place is None:
                return
            conflict = await thread_workspaces.untold_conflict(pool, workspace.opener, recorded)
            if conflict is None:
                return
            text = f"{thread_workspaces.conflict_message(conflict)}\n\n{CONFLICT_ONLY}"
            summary = f"Conflict with {conflict.target}, a fix is requested"
            try:
                async with thread_workspaces.with_folder_note(pool, workspace.opener, place, text) as noted_text:
                    await engine.inject(workspace.opener, noted_text, summary, "warning")
            except _ENGINE_FAILURES as exc:
                # After any other failure the agent may have the text: telling it again would cost a second turn.
                if _is_undelivered(exc):
                    await thread_workspaces.untell_conflict(pool, workspace.opener)
                raise


async def _follow_targets_forever(pool: ConnectionPool) -> None:
    reported: ReportedTips = {}
    await background.repeat(
        lambda: follow_targets(pool, reported), FOLLOW_SECONDS, "Following the workspaces' target branches failed"
    )


async def park_unused(pool: ConnectionPool) -> None:
    """Give back the slot of every workspace of this backend that rested for `PARK_AFTER`; failures are only logged."""
    for workspace in await asyncio.to_thread(workspace_follow_up_store.resting_workspaces, pool):
        if is_foreign_thread(workspace.opener):
            continue
        try:
            await _park_if_unused(pool, workspace)
        except (*_ENGINE_FAILURES, *_FACTORY_FAILURES) as exc:
            log.warning("The workspace of thread %s was not parked: %s", workspace.opener, exc)


async def _park_if_unused(pool: ConnectionPool, resting: RestingWorkspace) -> None:
    # Under the folder's lock no message starts a turn in it.
    async with workspace_follow_up_store.folder_lock(pool, resting.workspace_id) as is_locked:
        if not is_locked or not all([await _is_unused(thread_id) for thread_id in resting.thread_ids]):
            return
        workspace = await thread_workspaces.reconciled_workspace_of(pool, resting.opener)
        if workspace is None or workspace.path is None or workspace.state != "open" or workspace.follow_up is not None:
            return
        if await thread_workspaces.working_sessions(pool, resting.workspace_id):  # an idle thread's subagents
            return
        if not await asyncio.to_thread(_has_process_in, Path(workspace.path)):
            await thread_workspaces.park(pool, resting)


async def _is_unused(thread_id: str) -> bool:
    thread = await engine.get_thread(thread_id)
    is_idle = thread.status in engine.TURN_STARTING_STATUSES
    return is_idle and datetime.now(UTC) - datetime.fromisoformat(thread.updated_at) > PARK_AFTER


def _has_process_in(folder: Path) -> bool:
    """Whether a process works in *folder* or below, such as a server left running."""
    for process in Path("/proc").glob("[0-9]*"):
        try:
            cwd = (process / "cwd").readlink()
        except OSError:  # ended meanwhile, or another user's
            continue
        if cwd.is_relative_to(folder):
            return True
    return False


async def _park_unused_forever(pool: ConnectionPool) -> None:
    await asyncio.sleep(PARK_SECONDS)
    await background.repeat(lambda: park_unused(pool), PARK_SECONDS, "Parking unused workspaces failed")


async def _advance_quietly(pool: ConnectionPool) -> None:
    try:
        await advance(pool)
    except psycopg.OperationalError as exc:  # the database is down: every round fails until it is back
        log.warning("The pending workspace follow-ups were not read: %s", exc)
    except Exception:
        log.exception("Advancing the workspace follow-ups failed")


async def carry_on_forever(pool: ConnectionPool) -> None:
    """Advance the pending follow-ups, follow the target branches and park unused workspaces."""
    async with asyncio.TaskGroup() as rounds:
        rounds.create_task(_follow_targets_forever(pool))
        rounds.create_task(_park_unused_forever(pool))
        while True:
            # Not awaited, so that a slow step of one thread holds back no other.
            rounds.create_task(_advance_quietly(pool))
            await asyncio.sleep(POLL_SECONDS)
