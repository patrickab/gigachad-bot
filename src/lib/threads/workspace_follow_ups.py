"""Carries on by itself what a review or merge started, by the agent's tools or a click (contract workspace-follow-ups).

- Review (`review`): watch it, then hand its result to the thread's agent with what to do next
  - Changes requested: fix and review again or, after `MAX_REVIEWS`, leave the decision to the user
  - A rejection the reviewer did not accept: ask the user, and review again only once their ruling is reported
  - Failed, so nothing was judged: told why and to ask again with the same brief or, after `MAX_REVIEWS` or with the merge on
    hold, to leave the decision to the user. No fix and no merge follows
  - Approved: fix what is left. The merge follows once that turn completed, unless the agent held it for the user (`hold_merge`)
- Merge (`fix`): a pending one lands once the turn it waits for, if any, and the asking thread's latest one completed, no
  message waits in its queue and every session bound to the worktree is idle (contract central-worktree-rule). Watch the
  landing; one that failed on gates or a conflict goes to the agent with its detail unchanged, and the landing starts again
  under the same conditions, at most `MAX_FIX_ATTEMPTS` times
  - Until then it stays pending, also while the engine does not answer or the factory answers `busy`
  - Only the asking thread's own turns call it off by their end; how a reading turn or another session's ends does not matter
  - After a conflict the target is merged into the worktree first, so the agent finds the markers
  - After the last attempt, or a fix turn that did not complete, the user is told what still fails
  - Every other failure ends it: the workspace's `last_land` shows it, and a notice when the agent was to be woken after it
- Planned turn (`continue`): after a landing the agent is woken, where its review request chose (`new_worktree`)
  - With it: in a fresh workspace, for the work it planned for after the merge
  - Without: reading the main checkout, to report to the user what the whole session did, with its notes if it left any
  - Tried again while the engine is down or a turn runs, and within `MAX_WAKE_TRIES` without a free slot or when the thread
    cannot be moved. Any other failure ends it and the user is told
- Worktree request (`WorktreeRequest`, contract reading-session): the agent of a reading session is woken with its task in
  a worktree the same way, a fresh one or the one still open after a merge that failed for good. Not before its turn ended,
  no merge of the workspace is under way and the thread's own follow-up is done
- A reading session is moved back before it is given work in the worktree (a review's result, a fix, a conflict), which
  waits until its reading turn ended (`thread_workspaces.worktree_for_agent`)
- Parking (`park_unused`, every `PARK_SECONDS`): an open workspace gives its slot back once its threads rested for
  `PARK_AFTER`. Its work stays on its branch, where the next message goes on. Not with a merge to follow, a conflict or a
  process at work in the folder
- What the agent gets is injected context (`engine.inject`), never a user message
- Target branches (`follow_targets`, every `FOLLOW_SECONDS`): the factory keeps every worktree up to the branch it lands on.
  The backend adds what only a host can
  - `report_moved_targets`: a target branch that moved is reported, since the factory sees only its own landings by itself
  - `tell_conflicts`: a conflict a sync left goes to the opener's agent once no session works in the folder, each one once.
    The folder's lock (`workspace_follow_up_store.folder_lock`) keeps it apart from a message being sent

- Provides the background job `carry_on_forever(pool)`: `advance` every `POLL_SECONDS` in every worker, beside it the
  target branches and parking. With nothing pending a round is two indexed queries: no factory or engine call. While a
  review or landing runs each round reads the workspace, which starts a factory process only as
  `factory_workspaces.get_workspace` needs one
- Follow-up and request live on the thread's row, stored by `lib.threads.workspace_follow_up_store`, so they survive a restart
- A step happens at most once, across workers and restarts:
  - One worker advances a thread's follow-up at a time: a Postgres advisory lock per thread, gone with its process
    (`workspace_follow_up_store.follow_up_lock`, held by the Merge click too while it starts the landing)
  - A step with an effect (tell the agent, start the review or landing) is first claimed by `move_follow_up`, then run. Under the
    lock, a row found in a claimed step is one whose worker died in it: the effect is never repeated
  - A merge paused for a message (`answering`) lost its worker once nobody holds the thread's continuation lock. It ends with
    a notice: the agent may have the message, whose turn is unknown, so nothing tells when the merge could go on
  - A review's result that provably did not reach the engine is offered again, since the agent waits for it
- Rounds overlap, so a slow send or factory call of one thread holds back no other. A turn that still runs is not awaited:
  each round asks for its outcome anew, without the lock since asking has no effect. The outcome, also a failed turn's,
  comes only once the thread runs no turn
- A step that raised is tried again without end, after a pause that doubles up to `MAX_RETRY_SECONDS`; only its first failure is
  logged with a traceback. Each worker keeps its own pauses in memory, and a follow-up that moved on starts without one
- However many follow-ups are pending, a round waits for the database off the event loop only, and a step at work keeps no
  pooled connection of its own
- A preview leaves the follow-ups of threads it did not create alone (`lib.threads.own_threads`)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Literal

import psycopg

from lib.factory_client import factory_workspaces
from lib.factory_client.factory_cli import FactoryCallError, FactoryPluginMissing
from lib.factory_client.factory_workspaces import LANDABLE_STATES, SEVERITIES, FactoryBusy, UnknownToFactory
from lib.foundation import background
from lib.foundation.git import git_ok, git_text
from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed
from lib.previews.preview_runtime import PreviewError
from lib.threads import engine, spare_threads, thread_workspaces, workspace_follow_up_store, workspace_reviews
from lib.threads.own_threads import is_foreign_thread
from lib.threads.thread_workspaces import MAX_REVIEWS, SessionBusy, WorkspaceEnded
from lib.threads.workspace_follow_up_store import WorktreeRequest

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from lib.factory_client.factory_workspaces import WorkspaceConflict, WorkspaceLanding, WorkspaceReview
    from lib.factory_client.generated_models import RecordedConflict
    from lib.threads.thread_workspaces import TurnPlace
    from lib.threads.workspace_follow_up_store import PendingFollowUp, RestingWorkspace, WakeColumn

log = logging.getLogger(__name__)

POLL_SECONDS = 2
MAX_RETRY_SECONDS = 60
FOLLOW_SECONDS = 30
PARK_SECONDS = 600
PARK_AFTER = timedelta(hours=1)
# One per round while nothing is opened: the factory reports a landing before it frees the landed workspace's slot.
MAX_WAKE_TRIES = 15
MOVE_FAILURE_TRIES = 5  # what a try uses up that opened a real worktree, so only three of them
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
_ENGINE_CONFLICT = "conflict"
FIX_REQUEST = (
    "Merging this workspace failed. Fix the cause and commit the fix; the merge starts again by itself once you are done. "
    "What failed:"
)
CONFLICT_HINT = (
    "Files with conflict markers are ready to resolve. If there are none, commit your work, run `git merge {target}` in this "
    "worktree and resolve what it reports."
)
MESSAGE_INTERRUPTED = (
    "The merge was called off: the app stopped while it sent or took back a message of yours. Check whether that message is in "
    "the session, then start the merge again."
)
_ENGINE_FAILURES = (engine.EngineRejected, engine.EngineUnavailable, engine.EngineBadResponse, engine.ThreadNotFound)
# With `_ENGINE_CONFLICT`, the only failures that prove the engine did not take the text.
_UNDELIVERED = (engine.EngineUnreached, engine.EngineOutdated)
_FACTORY_FAILURES = (FactoryCallError, FactoryPluginMissing)
_UNREADABLE_WORKSPACE = (*_FACTORY_FAILURES, UpstreamContractError, UpstreamRequestFailed)


def _is_undelivered(exc: Exception) -> bool:
    """Whether the failed injection certainly gave the agent nothing."""
    return isinstance(exc, _UNDELIVERED) or getattr(exc, "code", None) == _ENGINE_CONFLICT


@dataclass(frozen=True)
class _Wake:
    """A turn the backend starts for work the agent left itself: planned after a landing, or a worktree request.

    - `ready_step`: its step until it is claimed as `telling`
    - `is_in_worktree`: else it reads the main checkout
    - `text`: may name the `{target}` the work landed on; `task` follows it unchanged
    - `failure`: the user's line when the agent cannot be woken
    """

    column: WakeColumn
    ready_step: Literal["landed", "waiting"]
    used_tries: int
    is_in_worktree: bool
    text: str
    task: str
    summary: str
    failure: str


def _planned_wake(follow_up: PendingFollowUp) -> _Wake:
    is_report = not follow_up.new_worktree
    report_text = NOTED_TURN if follow_up.after_merge else REPORT_TURN
    return _Wake(
        column="follow_up",
        ready_step="landed",
        used_tries=follow_up.attempt or 0,
        is_in_worktree=follow_up.new_worktree,
        text=report_text if is_report else PLANNED_TURN,
        task=follow_up.after_merge or "",
        summary="Merged, a summary is requested" if is_report else "Merged, going on with the planned work",
        failure="The merge is done, but the agent could not be woken after it",
    )


def _requested_wake(request: WorktreeRequest) -> _Wake:
    return _Wake(
        column="worktree_request",
        ready_step="waiting",
        used_tries=request.attempt or 0,
        is_in_worktree=True,
        text=REQUESTED_TURN,
        task=request.task,
        summary="Worktree ready, going on with the requested change",
        failure="The agent asked for a worktree, but could not be woken there",
    )


@dataclass(frozen=True)
class _FailedStep:
    pending: PendingFollowUp | WorktreeRequest
    pause_seconds: float
    retry_at: float  # on the monotonic clock


_failed_steps: dict[str, _FailedStep] = {}  # by thread


async def advance(pool: ConnectionPool) -> None:
    """Take the next step of every pending follow-up and due worktree request no other round is at."""
    pending = await asyncio.to_thread(_pending_by_thread, pool)
    own_thread_ids = [thread_id for thread_id in pending if not is_foreign_thread(thread_id)]
    await asyncio.gather(*(_advance_thread(pool, thread_id, pending[thread_id]) for thread_id in own_thread_ids))


def _pending_by_thread(pool: ConnectionPool) -> dict[str, PendingFollowUp | WorktreeRequest]:
    """A thread's follow-up comes before its request."""
    return workspace_follow_up_store.due_worktree_requests(pool) | workspace_follow_up_store.pending_follow_ups(pool)


async def _advance_thread(pool: ConnectionPool, thread_id: str, pending: PendingFollowUp | WorktreeRequest) -> None:
    """Take the thread's next step under its lock; a failure is logged and leaves the others alone."""
    failed = _failed_steps.get(thread_id)
    if failed and failed.pending != pending:
        failed = None
    if failed and time.monotonic() < failed.retry_at:
        return
    try:
        outcome = None
        if not isinstance(pending, WorktreeRequest) and pending.step == "waiting":
            outcome = await _turn_outcome(thread_id, pending)
            if outcome is None:
                return
        async with workspace_follow_up_store.follow_up_lock(pool, thread_id) as is_locked:
            if not is_locked:
                return
            # Read again: another round may have moved it on before this one got the lock.
            pending_now = await asyncio.to_thread(_pending_by_thread, pool)
            if pending_now.get(thread_id) != pending:
                return
            if isinstance(pending, WorktreeRequest):
                await _advance_wake(pool, thread_id, _requested_wake(pending), pending.step)
            else:
                await _advance_follow_up(pool, thread_id, pending, outcome)
            _failed_steps.pop(thread_id, None)
    except Exception as exc:
        pause_seconds = min(2 * (failed.pause_seconds if failed else POLL_SECONDS), MAX_RETRY_SECONDS)
        _failed_steps[thread_id] = _FailedStep(pending, pause_seconds, time.monotonic() + pause_seconds)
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
            await _advance_wake(pool, thread_id, _planned_wake(follow_up), follow_up.step)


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
    is_done = review is not None and review.state == "done"
    await asyncio.to_thread(workspace_reviews.record_end, pool, workspace.id, review if is_done else None)
    if review is None or not is_done:
        await workspace_follow_up_store.end_follow_up(pool, thread_id)
        return
    async with thread_workspaces.worktree_for_agent(pool, thread_id, workspace) as place:
        if place is not None:
            await _hand_over_review(pool, thread_id, follow_up, place, review)


async def _hand_over_review(
    pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp, place: TurnPlace, review: WorkspaceReview
) -> None:
    # Read before the step `telling`, in which a failed read would lose the result.
    disputed_ids = await asyncio.to_thread(workspace_reviews.disputed_ids, pool, place.workspace.id)
    # The target may have moved during the review: this turn is the agent's next step, so it is told here. Synced before the
    # step `telling`, which counts as possibly told after a restart: the sync can take long and tells the agent nothing.
    conflict = await _merge_target_in(pool, thread_id, place)
    if not await workspace_follow_up_store.move_follow_up(pool, thread_id, "reviewing", "telling"):
        if conflict is not None:
            await thread_workspaces.untell_conflict(pool, thread_id)
        return
    # Read again: a hold set or lifted until the step `telling` decides what the text says about the merge.
    follow_up = (await asyncio.to_thread(workspace_follow_up_store.pending_follow_ups, pool)).get(thread_id, follow_up)
    number = follow_up.attempt or 1
    try:
        is_approved = review.verdict == "approve"
        outcome: engine.InjectionOutcome = "success" if is_approved else "warning"
        if review.failure is None:
            text = _review_result(review, number, disputed_ids, is_merge_called_off=follow_up.is_merge_called_off)
        else:
            text = _review_failure(review.failure, number, is_merge_called_off=follow_up.is_merge_called_off)
        if conflict is not None:
            text = f"{thread_workspaces.conflict_message(conflict)}\n\n{text}"
        text = _with_way_back(place, text)
        turn = await engine.inject(thread_id, text, _review_summary(review, number), outcome)
    except _ENGINE_FAILURES as exc:
        if _is_undelivered(exc):
            if conflict is not None:
                await thread_workspaces.untell_conflict(pool, thread_id)
            await workspace_follow_up_store.move_follow_up(pool, thread_id, "telling", "reviewing")
        else:
            await _leave_review_to_user(pool, thread_id, f"the agent could not be given its result: {exc}")
        return
    if is_approved and await thread_workspaces.merge_after_review(pool, thread_id, turn, follow_up):
        return
    await workspace_follow_up_store.end_follow_up(pool, thread_id)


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


async def _settle_interrupted_start(
    pool: ConnectionPool, thread_id: str, job: Literal["reviewing", "landing"], text: str
) -> None:
    """Go on with a job whose worker died starting it when it visibly runs; else end, and the user is told *text*."""
    workspace = await thread_workspaces.workspace_of(pool, thread_id)
    if workspace is None or workspace.is_ended:
        return
    if workspace.state == job:
        if job == "reviewing":
            await asyncio.to_thread(workspace_reviews.ensure_started, pool, workspace.id, thread_id)
        await workspace_follow_up_store.move_follow_up(pool, thread_id, "starting", job)
        return
    if job == "reviewing":
        await asyncio.to_thread(workspace_reviews.record_end, pool, workspace.id, None)
    await thread_workspaces.tell(pool, thread_id, f"{text} Start it again.")
    await workspace_follow_up_store.end_follow_up(pool, thread_id)


def _with_way_back(place: TurnPlace, text: str) -> str:
    """*text* after the note that the agent is back in its worktree, when it was reading until now."""
    return f"{thread_workspaces.returned_message(place.workspace)}\n\n{text}" if place.is_moved_back else text


async def _turn_outcome(thread_id: str, follow_up: PendingFollowUp) -> engine.TurnOutcome | None:
    """How the turn the follow-up waits for ended; None while it may still end, also while the engine is down.

    One that waits for no turn goes on as after a completed one.
    """
    if follow_up.turn is None:
        return engine.TurnOutcome(status="completed")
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
        case "answering":
            await _settle_interrupted_message(pool, thread_id)
        case "waiting" if outcome is not None:
            await _act_on_turn_end(pool, thread_id, follow_up, outcome)


async def _settle_interrupted_message(pool: ConnectionPool, thread_id: str) -> None:
    """End a merge whose worker died while a message paused it; one still at work holds the lock and resumes the merge."""
    async with workspace_follow_up_store.continuation_lock(pool, thread_id) as is_locked:
        if not is_locked:
            return
        # Read again: the message may have resumed the merge before it freed the lock.
        follow_up = (await asyncio.to_thread(workspace_follow_up_store.pending_follow_ups, pool)).get(thread_id)
        if follow_up is None or follow_up.step != "answering":
            return
        await thread_workspaces.tell(pool, thread_id, MESSAGE_INTERRUPTED)
        await workspace_follow_up_store.end_follow_up(pool, thread_id)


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
        await workspace_follow_up_store.end_follow_up(pool, thread_id)
    elif follow_up.next_attempt is None:
        why = f"The merge failed again after {follow_up.attempt} fixes by the agent."
        await _give_up_fix(pool, thread_id, why)
    else:
        async with thread_workspaces.worktree_for_agent(pool, thread_id, workspace) as place:
            if place is not None:
                await _ask_for_fix(pool, thread_id, place, landing, follow_up.next_attempt)


async def _ask_for_fix(
    pool: ConnectionPool, thread_id: str, place: TurnPlace, landing: WorkspaceLanding, attempt: int
) -> None:
    if not await workspace_follow_up_store.move_follow_up(pool, thread_id, "landing", "asking", attempt=attempt):
        return
    text = f"{FIX_REQUEST}\n\n{landing.detail}"
    conflict = None
    if landing.reason == "conflict":
        text += f"\n\n{CONFLICT_HINT.format(target=place.workspace.target)}"
        conflict = await _merge_target_in(pool, thread_id, place)
    try:
        turn = await engine.inject(thread_id, _with_way_back(place, text), "Merge failed, a fix is requested", "error")
    except _ENGINE_FAILURES as exc:
        if conflict is not None:
            await thread_workspaces.untell_conflict(pool, thread_id)
        await _give_up_fix(pool, thread_id, f"The agent could not be asked to fix the failed merge: {exc}")
        return
    await workspace_follow_up_store.move_follow_up(pool, thread_id, "asking", "waiting", turn=turn)


async def _advance_wake(pool: ConnectionPool, thread_id: str, wake: _Wake, step: str) -> None:
    """Wake the idle agent; tried again within the limits of `MAX_WAKE_TRIES`."""
    if step == "telling":  # its worker died: the agent may have been woken, so it is not woken again
        await _leave_wake_to_user(pool, thread_id, wake, "waking it was interrupted.")
        return
    try:
        thread = await engine.get_thread(thread_id)
        await engine.require_move(thread_id)
    except engine.EngineUnavailable as exc:  # nothing was opened yet, so waiting for the engine costs nothing
        log.warning("Thread %s is not woken yet: %s", thread_id, exc)
        return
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
    """How many of the `MAX_WAKE_TRIES` the failure uses up: all when trying again cannot help."""
    if isinstance(exc, (SessionBusy, FactoryBusy)):
        return 1
    if not isinstance(exc, engine.EngineUnavailable):
        return MAX_WAKE_TRIES
    # genai-host restarting under the move, for one: the workspace opened for it was released, and the next try opens another.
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
    """The report changes no files, so it reads the main checkout and takes no slot."""
    workspace = await thread_workspaces.workspace_of(pool, thread_id)
    if workspace is None or workspace.state != "landed":  # a message of the user moved the session on
        await workspace_follow_up_store.drop_wake(pool, thread_id, wake.column)
        return
    async with spare_threads.place_for_turn(pool, thread_id, "report") as place:
        if place is None or place.is_running or not place.is_reading:
            return
        text = wake.text.format(target=place.workspace.target)
        await _wake(pool, thread_id, f"{text}\n\n{wake.task}" if wake.task else text, wake)


async def _wake(pool: ConnectionPool, thread_id: str, text: str, wake: _Wake) -> bool:
    """Start the turn; False when the agent was not reached or the user's message took its place."""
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
    """Sync the idle thread's worktree so that it holds the conflict's markers; a failure is only logged."""
    if place.is_running:
        return None
    try:
        return await thread_workspaces.conflict_to_tell(pool, thread_id, place.workspace)
    except _FACTORY_FAILURES as exc:
        log.warning("The target of thread %s's workspace was not merged in: %s", thread_id, exc)
    return None


async def _act_on_turn_end(
    pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp, outcome: engine.TurnOutcome
) -> None:
    """Land once the turn that fixed or scheduled the merge completed and no session works; any other end calls it off.

    The turns that ran since count too: a queued message's may have been stopped halfway, and its work would land.
    """
    if outcome.status == "completed":
        # Asked without the folder's lock first: a merge that waits long neither holds messages back nor reads the workspace.
        if not await thread_workspaces.are_sessions_idle(pool, thread_id):
            return
        latest_outcome = await _latest_outcome(thread_id, follow_up, outcome)
        if latest_outcome is None:
            return
        outcome = latest_outcome
    if outcome.status != "completed" and follow_up.is_scheduled_merge:
        await thread_workspaces.tell(pool, thread_id, f"The merge was called off: the agent's turn ended {outcome.status}.")
        await workspace_follow_up_store.end_follow_up(pool, thread_id)
        return
    if outcome.status != "completed":
        why = f"The agent's fix of the failed merge ended {outcome.status}, so the merge is not tried again."
        await _give_up_fix(pool, thread_id, why)
        return
    await _start_landing(pool, thread_id, follow_up)


async def _latest_outcome(
    thread_id: str, follow_up: PendingFollowUp, outcome: engine.TurnOutcome
) -> engine.TurnOutcome | None:
    """How the thread's latest turn in the worktree ended; None while a message is queued or a turn runs again.

    *outcome* when that is the turn waited for, when the merge waits for none, or when the thread reads the main checkout.
    """
    if follow_up.turn is None or (await engine.get_thread(thread_id)).is_read_only:
        return outcome
    if await engine.pending_messages(thread_id):
        return None
    latest_turn = await engine.latest_turn(thread_id)
    if latest_turn == follow_up.turn:
        return outcome
    try:
        return await engine.turn_outcome(thread_id, latest_turn)
    except engine.ThreadNotFound:  # an entry that no turn made, e.g. a compaction of the idle thread
        return outcome


async def _start_landing(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """Start the landing unless it has to wait on (`try_landing`); the user is told when the factory refuses it."""
    try:
        workspace = await thread_workspaces.workspace_of(pool, thread_id)
        # Reading an ended workspace already ended its follow-up.
        if workspace is not None and not workspace.is_ended:
            await thread_workspaces.try_landing(pool, thread_id, follow_up)
    except _FACTORY_FAILURES as exc:
        await thread_workspaces.tell(pool, thread_id, f"The merge did not start: {exc}")
        await workspace_follow_up_store.end_follow_up(pool, thread_id)


async def _give_up_fix(pool: ConnectionPool, thread_id: str, why: str) -> None:
    """End the attempts to land; the user is told *why* and what still fails."""
    workspace = await thread_workspaces.workspace_of(pool, thread_id)
    if workspace is not None and not workspace.is_ended and workspace.last_land is not None:
        text = f"{why} What fails:\n\n{workspace.last_land.detail}"
        await thread_workspaces.tell(pool, thread_id, text)
    await workspace_follow_up_store.end_follow_up(pool, thread_id)


# By repository and target branch: the tip last reported to the factory.
ReportedTips = dict[tuple[str, str], str]


async def follow_targets(pool: ConnectionPool, reported: ReportedTips) -> None:
    """One round over the open workspaces of this backend's threads."""
    open_workspaces = await asyncio.to_thread(workspace_follow_up_store.resting_workspaces, pool)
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
            await factory_workspaces.report_moved_target(repo, target)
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
        opened = await thread_workspaces.workspace_of(pool, workspace.opener)
        if opened is None or opened.is_ended:
            return
        async with thread_workspaces.worktree_for_agent(pool, workspace.opener, opened) as place:
            if place is None:
                return
            conflict = await thread_workspaces.untold_conflict(pool, workspace.opener, recorded)
            if conflict is None:
                return
            text = _with_way_back(place, f"{thread_workspaces.conflict_message(conflict)}\n\n{CONFLICT_ONLY}")
            try:
                await engine.inject(workspace.opener, text, f"Conflict with {conflict.target}, a fix is requested", "warning")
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
    """Give back the slot of every workspace of this backend's threads that nobody uses; a failure leaves the others alone."""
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
    """Advance the pending follow-ups in overlapping rounds, follow the target branches and park unused workspaces."""
    async with asyncio.TaskGroup() as rounds:
        rounds.create_task(_follow_targets_forever(pool))
        rounds.create_task(_park_unused_forever(pool))
        while True:
            rounds.create_task(_advance_quietly(pool))
            await asyncio.sleep(POLL_SECONDS)
