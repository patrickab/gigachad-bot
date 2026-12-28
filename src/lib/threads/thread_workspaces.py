"""Which factory workspace an agent thread works in (contract thread-workspaces), and its life from start to end.

- A thread's workspace is the factory's (`lib.factory_client.factory_workspaces`, the only way to it here) plus the follow-up
  the UI shows; the preview is reached only through `lib.previews.workspace_preview`
- Owns the rows of `thread_workspaces`, one per bound thread, and all their columns but those of
  `lib.threads.workspace_follow_up_store`, which records what is still to do for the workspace. Forks and side questions get a
  row naming the same workspace; only the opener's row (`is_opener`) releases it
- Once-only across the production workers, both settled in the database, which picks one winner:
  - the end notice: setting `ended_state` from NULL wins the thread's transcript notice and the preview's `forget`;
    a failure in either resets the claim, so a later read retries. It also ends the workspace's follow-up, or turns
    it into the one that wakes the agent after the landing
  - the conflict message: adding a file to `told_conflict` under the row's lock wins telling it, fewer files tell
    nothing; a sync without conflict, or a workspace that needs no sync, clears it, so a resolved conflict that recurs is
    told again; a send the engine refuses untells it
- A follow-up (contract workspace-follow-ups) is what the backend still does by itself after a review or merge was asked
  for. This module decides whether one is asked for, paused or held, and starts the landing. `lib.threads.workspace_follow_up_store`
  stores it and has the locks, `lib.threads.workspace_follow_ups` decides and runs the steps
  - `start_review` stores one to hand the review's result to the agent. Once a review approved, the merge follows by
    itself (`merge_after_review`), with the gates
  - `merge_now` (the agent's tool) and `land` (a click) merge without review, and without gates unless a failed merge is tried again
    (`skips_gates=False`)
  - No landing starts while any session bound to the worktree works (contract central-worktree-rule: opener, forks and side
    questions; a session waiting for an answer works too), for it deletes their folder. It stays pending in `waiting` instead.
    A reading session does not work there
  - `try_landing` checks the sessions, claims the step and calls the factory under one hold of the folder's lock. Whatever
    starts a turn in the folder for the user takes that lock too (`folder_for_turn`) and starts none there once a merge is
    under way: either the turn comes first and the merge waits, or the merge does. The factory's own check answers `busy`,
    which means not yet
  - The agent's notes for after the merge (`start_review`'s *after_merge*) go along. `_claim_end` turns the landed merge's
    follow-up into a `continue` one, which wakes the agent: to go on in a fresh worktree if it asked for one, else to report.
    It outlives the move to the fresh workspace, a message of the user takes its place (`drop_planned_turn`)
- A session is in its worktree or reading (contract reading-session): in the repository's main checkout, which it cannot
  change. The engine holds that fact (`ThreadSummary.is_read_only`), nothing here stores it
  - `place_for_turn` decides where the turn of a message, a command or a wake runs and moves the idle session there. It
    holds the thread's continuation lock until the turn started, so no other send or read moves the session meanwhile.
    Taking a queued message back holds it too (`kept_in_place`). The lock is not re-entrant: a read of the ended
    workspace under it (`_return_to_repository`) skips its own move
  - Reading: while the merge starts or runs and after the landing. A reading turn neither pauses nor delays the merge
  - `worktree_for_agent` is the same for work the backend gives the agent by itself: never waits, never reads
  - Locks are taken in the order continuation, folder; whoever holds the folder's first only tries the other
- A worktree request (`request_worktree`) is the change a reading agent asked a worktree for. `lib.threads.workspace_follow_ups`
  wakes the agent with it, or the next message that goes into a worktree takes it along
- The agent may start `MAX_REVIEWS` reviews (`review_rounds`) before the user has a say again: a click, a held merge or a
  message after the last one counts from zero
- A message only pauses a merge that did not start yet (`pause_merge`, step `answering`): it waits for the turn the message
  starts (`resume_merge`). The agent, told so with each message, holds it when the user objects (`hold_merge`). Whoever
  pauses a merge holds the continuation lock until it is resumed: a merge in `answering` without the lock is one whose
  worker died, which `lib.threads.workspace_follow_ups` ends with a notice
- `MergeUnderway` refuses only what would run in the folder of a starting or running merge, which the landing deletes: a
  message to a turn still at work there, or a Review click
- Deleting or archiving the opener releases the worktree (`release_opened`): refused while another bound session works
  (`SessionsAtWork`), the opener's own turn is interrupted first
- The context file (deviation `contextFiles`) lives under `$XDG_STATE_HOME/gigachad-bot/thread-workspaces/`, outside
  the worktree, one per workspace; forks share it through their copied config record. It is removed only once the
  workspace ended (or never got a thread): the engine reads it at every turn of an open workspace's threads
- A thread whose workspace ended goes on in a fresh one: after a release with its next message, after a landing once its
  agent asked for it. That moves the engine's session into the new folder and makes the thread its opener. A target branch
  deleted since is replaced by the repository's default branch, which the user is told. A fork of a landed thread gets one
  of its own. The binding changes last, so a failure in between leaves the ended one and the next try starts over
  - The agent must learn that its old worktree is gone, for its history is full of paths into it: `continuation_untold`
    is set with the new binding and cleared once a note saying so reached it, so a refused send does not lose the note
  - After a release the fresh one works on the released one's branch, which holds all its work. One the factory no longer
    knows refuses: nothing tells what its branch held
- That it reads the main checkout is told once per workspace and state of its merge (`told_reading`), not with every message:
  the engine keeps it from writing there anyway. A fork and a rewound thread are told anew, for they may lack the note
- `park` releases a workspace nobody uses, so that its slot serves other work; `lib.threads.workspace_follow_ups` decides when
- A bound workspace the factory no longer knows counts as released, described by what the row kept from its opening
- A factory refusal escapes as `lib.factory_client.factory_cli.FactoryCallError`, except on open where sessions work in the main
  checkout (no registered repository, no committed `factory.yaml`, `worktree: false`), which answers None; callers
  check thread ownership themselves
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from config import state_dir
from lib.factory_client import factory_workspaces
from lib.factory_client.factory_cli import FactoryCallError, FactoryPluginMissing
from lib.factory_client.factory_workspaces import (
    ENDED_STATES,
    LANDABLE_STATES,
    SYNCABLE_STATES,
    WORKING_STATES,
    FactoryBusy,
    GateProgress,
    NoWorktreeHere,
    RecordedConflict,
    UnknownToFactory,
    Workspace,
    WorkspaceBase,
    WorkspaceConflict,
    WorkspaceTargets,
)
from lib.foundation.git import GitError, git_text, remembered_main_checkout
from lib.foundation.git_worktree import branches_with_unmerged_work
from lib.foundation.upstream import UpstreamContractError
from lib.previews import workspace_preview
from lib.threads import engine, thread_owners, workspace_follow_up_store, workspace_reviews
from lib.threads.thread_configs import ThreadConfigs
from lib.threads.thread_ui_parts import ThreadUiParts, UiPart
from lib.threads.workspace_follow_up_store import MAX_FIX_ATTEMPTS, FollowUpPending, PendingFollowUp, WorktreeRequest
from lib.threads.workspace_reviews import ReviewRound

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from psycopg_pool import ConnectionPool

    from lib.previews.workspace_preview import WorkspacePreview
    from lib.threads.thread_configs import Deviations
    from lib.threads.workspace_follow_up_store import RestingWorkspace
    from lib.threads.workspace_reviews import ReviewFix

log = logging.getLogger(__name__)

NOTICE_TOOL = "workspace"

# Review, fix, review, fix, review: then the user decides.
MAX_REVIEWS = 3
REVIEW_REQUEST = (
    "The user clicked Review, fix & merge. Commit open work, then call the `review_fix_merge` tool with a brief of what the "
    "user wanted and which choices were deliberate."
)

# What starts the turn a place is asked for: the user's message or harness command, or the backend waking the agent
# for work in a worktree or for its report after a landing.
TurnStarter = Literal["message", "command", "work", "report"]
# How long a delete or archive waits for the interrupted turn's end and for the factory to see it.
TURN_END_WAIT_SECONDS = 10.0
_TURN_END_RETRY_SECONDS = 0.3


class NoThreadWorkspace(Exception):
    """The thread works in no workspace."""


class WorkspaceEnded(Exception):
    """The thread's workspace ended and no turn or `!` command can start now; the message says why."""


class MergeUnderway(WorkspaceEnded):
    """The workspace's merge starts or runs: a turn started now would lose its folder."""

    def __init__(self) -> None:
        super().__init__("The merge is under way. Send your message again once it has ended.")


class SessionBusy(WorkspaceEnded):
    """The session moves or its running turn is in the way: the same works in a moment."""


class MessageAlreadySent(Exception):
    """The thread holds a message with this key: the send is a repeat and must change nothing."""


class NotReading(Exception):
    """The agent asked for a worktree though it can change files where it is."""

    def __init__(self) -> None:
        super().__init__(
            "This session is not read-only: it already works in its worktree. Make the change there now, no other worktree opens."
        )


class WorkspaceParked(WorkspaceEnded):
    """The workspace was given back since the caller read it."""

    def __init__(self) -> None:
        super().__init__("This session's workspace was just parked. Send a message to go on with its work.")


class WorkspaceBusy(Exception):
    """The workspace's state allows no review or merge now; the message names the state."""

    def __init__(self, workspace: ThreadWorkspace) -> None:
        super().__init__(f"The workspace is in state `{workspace.state}`, so this cannot start now.")


class SessionsAtWork(Exception):
    """Sessions work in the worktree that was to be released; the message names them."""

    def __init__(self, sessions: list[WorkingSession]) -> None:
        names = ", ".join(session.display_name for session in sessions)
        super().__init__(f"This session's worktree is still in use by {names}. Stop that work or wait for its end, then try again.")


class ReviewLimitReached(Exception):
    """The agent had its `MAX_REVIEWS` reviews since the user last had a say."""

    def __init__(self) -> None:
        super().__init__(
            f"This was reviewed {MAX_REVIEWS} times since the user last had a say. Report the open findings and let the user decide."
        )


class NoMergePending(Exception):
    """No merge is to follow by itself, or it started already."""

    def __init__(self) -> None:
        super().__init__("No merge is pending that could be held.")


class NoHeldMerge(Exception):
    """No review runs whose merge is on hold."""

    def __init__(self) -> None:
        super().__init__(
            "No review is running with its merge on hold. Call `review_fix_merge`: while neither the work nor its target "
            "changed since an approval, it merges without another review."
        )


class WorkingSession(BaseModel):
    """A session bound to the workspace that runs a turn, or waits in one for an answer."""

    thread_id: str
    title: str | None
    is_side_question: bool

    @property
    def display_name(self) -> str:
        kind = "side question" if self.is_side_question else "session"
        return f"the {kind} \"{self.title}\"" if self.title else f"an untitled {kind}"


class FollowUp(BaseModel):
    """What the backend does next by itself: `merge` once no session works in the worktree, or `fix` a failed landing.

    - `attempt`: which fix this is, from 1 to `max_attempts`; None for a merge
    - `waits_for`: the bound sessions that work now, the asking and the reading one included. Filled by
      `as_shown` for the UI only
    """

    kind: Literal["merge", "fix"]
    attempt: int | None
    max_attempts: int = MAX_FIX_ATTEMPTS
    waits_for: list[WorkingSession]


class ThreadWorkspace(WorkspaceBase):
    """A thread's factory workspace: its branch, its folder (None once released) and its state.

    - `has_uncommitted_changes`: its folder holds changed or new files no commit holds. Filled by `as_shown` for the UI only
    - `has_unmerged_work`: its target lacks commits of its branch or uncommitted files. Filled by `as_shown` for the UI only
    - `gate_progress`: how far the gates of its landing or full run are. Filled by `as_shown` for the UI only
    - `review_rounds`: every review with its fix, the oldest first. Filled by `as_shown` for the UI only
    """

    conflict: WorkspaceConflict | None
    follow_up: FollowUp | None
    has_uncommitted_changes: bool = False
    has_unmerged_work: bool = False
    gate_progress: GateProgress | None = None
    review_rounds: list[ReviewRound] = Field(default=[])

    @property
    def is_ended(self) -> bool:
        """The workspace landed or was released: no turn starts in it and it has no preview."""
        return self.state in ENDED_STATES


@dataclass(frozen=True)
class TurnPlace:
    """Where a thread's turn runs: in the worktree of *workspace*, or reading the repository's main checkout.

    - `is_running`: the thread already runs a turn there, which takes in what is sent
    - `is_merging`: the merge starts or runs
    - `is_moved_back`: the session was reading until now
    - `request`: the agent's worktree request this turn carries out
    """

    workspace: ThreadWorkspace
    is_reading: bool = False
    is_running: bool = False
    is_merging: bool = False
    is_moved_back: bool = False
    request: WorktreeRequest | None = None


@dataclass(frozen=True)
class ShellPlace:
    """The folder a `!` command runs in."""

    folder: Path
    is_read_only: bool


@dataclass(frozen=True)
class OpenedWorkspace:
    """A workspace opened for a thread about to start, with the context file that tells its agent so."""

    workspace: ThreadWorkspace
    folder: Path
    context_file: Path

    def with_context_file(self, deviations: Deviations) -> Deviations:
        """*deviations* plus the context file, after the context files they already add."""
        context_files = [*(deviations.context_files or []), str(self.context_file)]
        return deviations.model_copy(update={"context_files": context_files})


@dataclass(frozen=True)
class _Binding:
    workspace_id: str
    is_opener: bool
    title: str
    repo: str
    branch: str
    target: str

    def as_released(self) -> ThreadWorkspace:
        """The workspace as a released one, for a workspace the factory no longer knows."""
        return ThreadWorkspace(
            id=self.workspace_id,
            title=self.title,
            repo=self.repo,
            branch=self.branch,
            target=self.target,
            path=None,
            state="released",
            behind=0,
            conflict=None,
            last_land=None,
            review=None,
            follow_up=None,
        )


async def workspace_targets(cwd: Path) -> WorkspaceTargets | None:
    """The branches a new thread in *cwd* can start from, or why it gets no worktree; None when *cwd* lies outside git
    or in a submodule.

    A repository the factory does not know yet is one without a setup.
    """
    try:
        return await factory_workspaces.list_targets(cwd)
    except UnknownToFactory:
        checkout = await asyncio.to_thread(remembered_main_checkout, cwd)
        # A submodule cannot be set up: its git dir lies in its superproject's
        if checkout is None or not (checkout / ".git").is_dir():
            return None
        return WorkspaceTargets(current=None, branches=[], no_worktree="unconfigured")


async def open_workspace(
    cwd: Path, title: str, owner: str, target: str | None = None, earlier_id: str | None = None
) -> OpenedWorkspace | None:
    """Open a workspace for a new thread in *cwd*, prepare its preview (it runs nothing yet) and write its context file.

    It forks from and lands on the branch *target*, the repository's default branch without one. With *earlier_id* it goes
    on with that ended workspace: on its branch after a release, afresh after a landing.

    None when the factory does not know the repository of *cwd* or its sessions work in the main checkout. A failure after
    the open releases the workspace.
    """
    try:
        opened = await factory_workspaces.open_workspace(cwd, title, owner, target, earlier_id)
    except (UnknownToFactory, NoWorktreeHere):
        if target is None and earlier_id is None:
            return None
        raise
    workspace = _thread_workspace(opened)
    try:
        if workspace.path is None:
            raise UpstreamContractError(f"The factory opened workspace {workspace.id} without a folder")
        folder = Path(workspace.path)
        preview = await asyncio.to_thread(workspace_preview.prepare, workspace.id, Path(workspace.repo), folder)
        context_file = await asyncio.to_thread(_write_context_file, workspace, preview)
    except BaseException:
        await release_unbound(workspace.id)
        raise
    return OpenedWorkspace(workspace=workspace, folder=folder, context_file=context_file)


async def release_unbound(workspace_id: str) -> None:
    """Release a workspace no thread is bound to, forget its preview and drop its context file.

    A failure is logged: the caller's error, which made the thread not start, is the one that escapes.
    """
    try:
        await factory_workspaces.release_workspace(workspace_id)
        await asyncio.to_thread(workspace_preview.forget, workspace_id)
        _context_file_of(workspace_id).unlink(missing_ok=True)
    except Exception:
        log.exception("Releasing workspace %s of a thread that did not start failed", workspace_id)


async def bind_opener(pool: ConnectionPool, thread_id: str, opened: OpenedWorkspace) -> None:
    """Bind the thread the workspace was opened for; it alone releases it."""
    await asyncio.to_thread(_insert_binding, pool, thread_id, opened.workspace)


async def bind_to_parent(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None:
    """Bind a fork or side question to its parent's workspace; nothing when the parent has none."""
    await asyncio.to_thread(_copy_binding, pool, thread_id, parent_thread_id)


async def workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None:
    """The thread's workspace as the factory reports it now, reconciled; None when the thread has none."""
    binding = await asyncio.to_thread(_binding_of, pool, thread_id)
    if binding is None:
        return None
    try:
        workspace = await factory_workspaces.get_workspace(binding.workspace_id)
    except UnknownToFactory:
        return await _reconciled(pool, thread_id, binding.as_released())
    if workspace.branch != binding.branch:  # renamed through the factory, e.g. by the agent; `unmerged_threads` reads the row
        await asyncio.to_thread(_store_branch, pool, binding.workspace_id, workspace.branch)
    return await _reconciled(pool, thread_id, _thread_workspace(workspace))


async def running_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None:
    """The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released."""
    workspace = await workspace_of(pool, thread_id)
    if workspace is None or not workspace.is_ended:
        return workspace
    raise WorkspaceEnded(f"{_end_reason(workspace)} {_way_on(workspace)}")


async def refuse_repeat(thread_id: str, message_key: str) -> None:
    """`MessageAlreadySent` when the thread holds a message with *message_key*."""
    if await engine.sent_turn(thread_id, message_key) is not None:
        raise MessageAlreadySent


@asynccontextmanager
async def place_for_turn(
    pool: ConnectionPool, thread_id: str, starter: TurnStarter, message_key: str | None = None
) -> AsyncIterator[TurnPlace | None]:
    """Keep the thread where its next turn belongs, moved there, while the body starts that turn; None without a workspace.

    - A message takes the place of the turn planned after a landing, also when it is refused: the user may object to that work
    - Work wants a worktree, so a landed workspace is replaced by a fresh one, as a released one always is
    - `WorkspaceEnded` when the turn cannot start now; the message says why
    - With a *message_key* nothing changes before the lock is held and the message is known to be new, else
      `MessageAlreadySent`: an earlier attempt may hold the lock. Without a workspace the caller checks
    """
    if await asyncio.to_thread(_binding_of, pool, thread_id) is None:
        yield None
        return
    if starter == "message" and message_key is None:
        await workspace_follow_up_store.drop_planned_turn(pool, thread_id)
    async with workspace_follow_up_store.awaited_continuation_lock(pool, thread_id) as is_locked, AsyncExitStack() as held_folder:
        if not is_locked:
            raise SessionBusy("This session is being moved to another folder. Send again in a moment.")
        if message_key is not None:
            await refuse_repeat(thread_id, message_key)
        while not (place := await _place_now(pool, thread_id, starter)).is_reading:
            try:
                await held_folder.enter_async_context(folder_for_turn(pool, thread_id, place.workspace.id))
            except (WorkspaceParked, MergeUnderway):  # since the read: look again where the turn belongs now
                continue
            thread = await engine.get_thread(thread_id)
            place = replace(place, is_moved_back=await _return_to_worktree(pool, thread, place.workspace))
            break
        yield place


async def _place_now(pool: ConnectionPool, thread_id: str, starter: TurnStarter) -> TurnPlace:
    """Where the turn belongs as things are now; an idle session is moved to read or into a fresh workspace."""
    workspace = await workspace_of(pool, thread_id)
    if workspace is None:
        raise WorkspaceEnded("This session was removed.")
    if starter == "message":  # again: this read may have been the first to notice the landing
        await workspace_follow_up_store.drop_planned_turn(pool, thread_id)
    if starter == "command" and workspace.state == "released":
        raise WorkspaceEnded(f"{_end_reason(workspace)} {_way_on(workspace)}")
    thread = await engine.get_thread(thread_id)
    is_merging = await _is_merging(pool, workspace)
    if thread.status not in engine.TURN_STARTING_STATUSES:
        return _place_of_running_turn(thread, workspace, is_merging=is_merging)
    request = await asyncio.to_thread(workspace_follow_up_store.worktree_request_of, pool, thread_id) if starter == "message" else None
    needs_worktree = starter == "work" or request is not None
    if is_merging or (workspace.state == "landed" and not needs_worktree):
        await _read_main_checkout(pool, thread, workspace)
        return TurnPlace(workspace, is_reading=True, is_merging=is_merging)
    if workspace.is_ended:
        workspace = await _continue_in_fresh_workspace(pool, thread_id, workspace)
    return TurnPlace(workspace, request=request)


def _place_of_running_turn(thread: engine.ThreadSummary, workspace: ThreadWorkspace, *, is_merging: bool) -> TurnPlace:
    """The running turn takes in what is sent, unless it works in a folder that is gone or about to be."""
    if not thread.is_read_only and workspace.is_ended:
        raise SessionBusy(f"{_end_reason(workspace)} Send again once the running turn has ended.")
    if not thread.is_read_only and is_merging:
        raise MergeUnderway
    return TurnPlace(workspace, is_reading=thread.is_read_only, is_running=True, is_merging=is_merging)


@asynccontextmanager
async def worktree_for_agent(
    pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace
) -> AsyncIterator[TurnPlace | None]:
    """Keep the thread in its open worktree while the body gives its agent work there, moved back when it was reading.

    None while that has to wait: for a running reading turn, or as the session is being moved.
    """
    async with workspace_follow_up_store.continuation_lock(pool, thread_id) as is_locked:
        yield await _place_for_agent(pool, thread_id, workspace) if is_locked else None


async def _place_for_agent(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> TurnPlace | None:
    try:
        thread = await engine.get_thread(thread_id)
    except engine.ThreadNotFound:  # giving its agent the work fails with that reason
        return TurnPlace(workspace)
    is_running = thread.status not in engine.TURN_STARTING_STATUSES
    if is_running and thread.is_read_only:
        return None
    return TurnPlace(workspace, is_running=is_running, is_moved_back=await _return_to_worktree(pool, thread, workspace))


async def shell_place(pool: ConnectionPool, thread_id: str) -> ShellPlace:
    """Where a `!` command of the thread runs; it moves no session. `WorkspaceEnded` after a release."""
    workspace = await workspace_of(pool, thread_id)
    if workspace is not None and workspace.state == "released":
        raise WorkspaceEnded(f"{_end_reason(workspace)} {_way_on(workspace)}")
    if workspace is not None and (workspace.state == "landed" or await _is_merging(pool, workspace)):
        return ShellPlace(Path(workspace.repo), is_read_only=True)
    thread = await engine.get_thread(thread_id)
    return ShellPlace(Path(thread.cwd), is_read_only=thread.is_read_only)


async def _is_merging(pool: ConnectionPool, workspace: ThreadWorkspace) -> bool:
    """Whether the workspace's merge starts or runs; not one that still waits."""
    return workspace.state == "landing" or (not workspace.is_ended and await _is_merge_claimed(pool, workspace.id))


async def _is_merge_claimed(pool: ConnectionPool, workspace_id: str) -> bool:
    follow_up = await asyncio.to_thread(workspace_follow_up_store.follow_up_of, pool, workspace_id)
    return follow_up is not None and follow_up.kind == "fix" and follow_up.step in ("starting", "landing")


async def _read_main_checkout(pool: ConnectionPool, thread: engine.ThreadSummary, workspace: ThreadWorkspace) -> None:
    """Have the idle *thread* read the repository's main checkout, without the workspace's context file.

    The engine refuses a turn that names a deleted context file, and what it says holds for the worktree only.
    """
    if thread.cwd != workspace.repo or not thread.is_read_only:
        await engine.move_thread(thread.thread_id, Path(workspace.repo), read_only=True)
    await _replace_context_file(pool, thread.thread_id, None)


async def _return_to_worktree(pool: ConnectionPool, thread: engine.ThreadSummary, workspace: ThreadWorkspace) -> bool:
    """Move an idle *thread* that was reading back into its open worktree; whether it was."""
    is_in_worktree = not thread.is_read_only and thread.cwd != workspace.repo
    if is_in_worktree or thread.status not in engine.TURN_STARTING_STATUSES or workspace.path is None:
        return False
    # The move last: a thread it did not reach is still found reading.
    await _replace_context_file(pool, thread.thread_id, _context_file_of(workspace.id))
    await engine.move_thread(thread.thread_id, Path(workspace.path))
    return True


async def _replace_context_file(pool: ConnectionPool, thread_id: str, context_file: Path | None) -> None:
    """Make *context_file* the thread's only one of a workspace."""
    path = None if context_file is None else str(context_file)
    await asyncio.to_thread(ThreadConfigs(pool).replace_context_file, thread_id, str(_context_folder()), path)


@asynccontextmanager
async def folder_for_turn(pool: ConnectionPool, thread_id: str, workspace_id: str) -> AsyncIterator[None]:
    """Keep the workspace from being merged, released or synced while the body starts a turn of the thread in its folder.

    `WorkspaceEnded` when the folder stays in use, `WorkspaceParked` when the thread no longer works there, `MergeUnderway`
    when a merge came first.
    """
    async with workspace_follow_up_store.awaited_folder_lock(pool, workspace_id) as is_locked:
        if not is_locked:
            raise SessionBusy("This session's folder is in use. Send again in a moment.")
        if not await is_bound_to_open(pool, thread_id, workspace_id):
            raise WorkspaceParked
        if await _is_merge_claimed(pool, workspace_id):
            raise MergeUnderway
        yield


async def is_bound_to_open(pool: ConnectionPool, thread_id: str, workspace_id: str) -> bool:
    """Whether the thread still works in the workspace and nobody recorded its end; asks the database, not the factory."""
    return await asyncio.to_thread(_is_bound_to_open, pool, thread_id, workspace_id)


@asynccontextmanager
async def kept_in_place(pool: ConnectionPool, thread_id: str) -> AsyncIterator[None]:
    """Hold the continuation lock while the body takes a message of the thread back; no lock without a workspace.

    `SessionBusy` when another still holds it after `CONTINUATION_WAIT_SECONDS`.
    """
    if await asyncio.to_thread(_binding_of, pool, thread_id) is None:
        yield
        return
    async with workspace_follow_up_store.awaited_continuation_lock(pool, thread_id) as is_locked:
        if not is_locked:
            raise SessionBusy("This session is busy, so the message was not taken back. Try again in a moment.")
        yield


async def _continue_in_fresh_workspace(pool: ConnectionPool, thread_id: str, ended: ThreadWorkspace) -> ThreadWorkspace:
    """Open the idle thread a workspace that follows its *ended* one and move it there."""
    await engine.require_move(thread_id)  # an outdated engine is asked again and again: no worktree per attempt
    owner = await asyncio.to_thread(thread_owners.owner_of, pool, thread_id)
    opened = await _open_next_workspace(ended, str(owner))
    if opened is None:
        raise WorkspaceEnded(
            f"{_end_reason(ended)} The factory no longer knows it or `{ended.repo}`: start a new session to continue."
        )
    try:
        await engine.move_thread(thread_id, opened.folder)
        await _replace_context_file(pool, thread_id, opened.context_file)
        await asyncio.to_thread(_rebind, pool, thread_id, ended.id, opened.workspace)
    except BaseException:
        await release_unbound(opened.workspace.id)
        raise
    target = opened.workspace.target
    replacement = "" if target == ended.target else f" `{ended.target}` no longer exists, so merges now go into `{target}`."
    origin = f"fresh from `{target}`" if ended.state == "landed" else "with its earlier work"
    notice = f"This session continues on branch `{opened.workspace.branch}`, {origin}.{replacement}"
    await tell(pool, thread_id, notice)
    return opened.workspace


async def _open_next_workspace(ended: ThreadWorkspace, owner: str) -> OpenedWorkspace | None:
    """A workspace on the target of the *ended* one, on the default branch when that target was deleted since.

    None when the factory no longer knows the repository or the released workspace. The session has a worktree already, so
    it gets the next one also where new sessions get none.
    """
    repo = Path(ended.repo)
    for target in (ended.target, None):
        with suppress(UnknownToFactory):
            if ended.state == "landed":
                # Named only where it has to be: a landed workspace the factory forgot is no reason to refuse
                with suppress(NoWorktreeHere):
                    if opened := await open_workspace(repo, ended.title, owner, target):
                        return opened
            return await open_workspace(repo, ended.title, owner, target, ended.id)
    return None


async def conflict_to_tell(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> WorkspaceConflict | None:
    """Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told.

    A workspace the factory cannot sync now (landing, ended) is left as it is. One that is not behind and has no
    conflict needs no sync, which would cost a factory process: only what was told of an earlier conflict is forgotten.
    """
    if workspace.state not in SYNCABLE_STATES:
        return None
    is_up_to_date = workspace.behind == 0 and workspace.conflict is None
    if is_up_to_date:
        await untell_conflict(pool, thread_id)
        return None
    return await untold_conflict(pool, thread_id, await factory_workspaces.sync_workspace(workspace.id))


async def untold_conflict(
    pool: ConnectionPool, thread_id: str, recorded: RecordedConflict | None
) -> WorkspaceConflict | None:
    """The *recorded* conflict, its files sorted, when it holds one the thread's agent was not told yet; now marked told."""
    if recorded is None:
        await untell_conflict(pool, thread_id)
        return None
    is_new = await asyncio.to_thread(_mark_told, pool, thread_id, recorded)
    return WorkspaceConflict(files=sorted(recorded.files), target=recorded.target) if is_new else None


async def untell_conflict(pool: ConnectionPool, thread_id: str) -> None:
    """Forget what was told of the conflict: it is resolved, or the send carrying it did not reach the agent."""
    await asyncio.to_thread(_clear_told, pool, thread_id)


async def is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> bool:
    """Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone."""
    return await asyncio.to_thread(_is_continuation_untold, pool, thread_id, workspace.id)


async def mark_folder_told(pool: ConnectionPool, thread_id: str, place: TurnPlace) -> None:
    """Record that the thread's agent got the `folder_note` of *place*."""
    if place.is_reading:
        await asyncio.to_thread(_store_told_reading, pool, thread_id, _reading_state(place))
    else:
        await asyncio.to_thread(_mark_continuation_told, pool, thread_id, place.workspace.id)
        await forget_told_reading(pool, thread_id)


async def forget_told_reading(pool: ConnectionPool, thread_id: str) -> None:
    """Have the agent told again that it reads: its conversation may no longer hold the note."""
    await asyncio.to_thread(_store_told_reading, pool, thread_id, None)


@dataclass(frozen=True)
class FolderNote:
    """What the agent is told of the folder its turn runs in, and the line the user sees for it."""

    text: str
    summary: str


async def folder_note(pool: ConnectionPool, thread_id: str, place: TurnPlace | None) -> FolderNote | None:
    """What the agent was not told yet of the folder its turn runs in: that it reads, or that its worktree is new or back.

    Once it reached the agent, `mark_folder_told`.
    """
    if place is None:
        return None
    workspace = place.workspace
    if place.is_reading:
        if await asyncio.to_thread(_told_reading, pool, thread_id) == _reading_state(place):
            return None
        return FolderNote(reading_message(place), "Reads the main checkout")
    if await is_continuation_untold(pool, thread_id, workspace):
        return FolderNote(continuation_message(workspace), f"New worktree on {workspace.branch}")
    # Also when an earlier move back was not told: the last the agent heard is that it reads.
    if place.is_moved_back or await asyncio.to_thread(_told_reading, pool, thread_id) is not None:
        return FolderNote(returned_message(workspace), f"Back in the worktree on {workspace.branch}")
    return None


def _reading_state(place: TurnPlace) -> str:
    return f"{place.workspace.id}:{'merging' if place.is_merging else place.workspace.state}"


def continuation_message(workspace: ThreadWorkspace) -> str:
    """The note that tells the agent it works in a fresh worktree now.

    It holds after a landing and after a release: the branch has the earlier work in both cases.
    """
    return (
        f"Your old worktree is gone, never use its path: another session may work there. You now work in `{workspace.path}` on "
        f"branch `{workspace.branch}`, which lands on `{workspace.target}` and holds this session's committed work. Ignored files and "
        "processes were not kept. Read files again before you edit them."
    )


def returned_message(workspace: ThreadWorkspace) -> str:
    """The note that tells an agent that was reading that it can change its worktree again."""
    return (
        f"You are back in your worktree `{workspace.path}` on branch `{workspace.branch}`, which lands on `{workspace.target}`, "
        "and can change files. Read files again before you edit them."
    )


def reading_message(place: TurnPlace) -> str:
    """The note that tells the agent what it reads and how it gets to change something."""
    workspace = place.workspace
    if place.is_merging:
        work = "This session's work is still merging, without you: the checkout lacks it so far."
    elif workspace.state == "landed":
        work = f"This session's work landed on `{workspace.target}`."
    else:
        work = f"This session's work is not merged: it is on branch `{workspace.branch}`."
    return f"You now read the main checkout `{workspace.repo}` and cannot change it. {work} For a change call `request_worktree`."


def conflict_message(conflict: WorkspaceConflict) -> str:
    """The note that tells the agent to resolve the conflict."""
    files = ", ".join(f"`{file}`" for file in conflict.files)
    return (
        f"This worktree conflicts with `{conflict.target}` in {files}. "
        "Resolve the conflict markers in these files and commit before you continue. If there are none, commit your work, run "
        f"`git merge {conflict.target}` in this worktree and resolve what it reports."
    )


async def request_review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace:
    """Have the thread's agent start the review of its open workspace with a brief of its own, for a click.

    `SessionBusy` during a reading turn, which cannot commit open work, or while the session is being moved or sent to.
    """
    binding = await _require_binding(pool, thread_id)
    await _refuse_while_following_up(pool, binding)
    workspace = await workspace_of(pool, thread_id)
    if workspace is None:
        raise NoThreadWorkspace(thread_id)
    if workspace.state != "open":
        raise WorkspaceBusy(workspace)
    in_folder = folder_for_turn(pool, thread_id, workspace.id)
    async with in_folder, worktree_for_agent(pool, thread_id, workspace) as place:
        if place is None:
            raise SessionBusy("This session is busy. Try again in a moment, or once its running turn has ended.")
        await asyncio.to_thread(workspace_follow_up_store.store_review_rounds, pool, thread_id, 0)
        text = f"{returned_message(workspace)}\n\n{REVIEW_REQUEST}" if place.is_moved_back else REVIEW_REQUEST
        await engine.inject(thread_id, text, "Review requested")
    return workspace


async def request_worktree(pool: ConnectionPool, thread_id: str, task: str) -> None:
    """Have the reading thread's agent woken in a worktree with *task* once its turn ended; replaces an earlier request.

    `NoThreadWorkspace` or `NotReading` when it can change files where it is.
    """
    await _require_binding(pool, thread_id)
    if not (await engine.get_thread(thread_id)).is_read_only:
        raise NotReading
    await asyncio.to_thread(workspace_follow_up_store.store_worktree_request, pool, thread_id, WorktreeRequest(task=task))


async def start_review(
    pool: ConnectionPool, thread_id: str, brief: str, after_merge: str = "", *, new_worktree: bool = False
) -> int:
    """Start the review of the thread's workspace with the agent's *brief*, its result handed to the agent; its number.

    Once the merge that follows landed, the agent is woken with its notes *after_merge*: to go on in a fresh worktree with
    *new_worktree*, else to report from the repository's main checkout, which takes no slot.

    `ReviewLimitReached` once the agent used up its reviews, `FollowUpPending` while a review or merge is under way.
    """
    binding = await _require_binding(pool, thread_id)
    number = await asyncio.to_thread(workspace_follow_up_store.review_rounds, pool, thread_id) + 1
    if number > MAX_REVIEWS:
        raise ReviewLimitReached
    follow_up = PendingFollowUp(kind="review", attempt=number, step="starting", after_merge=after_merge, new_worktree=new_worktree)
    async with _starting_follow_up(pool, thread_id, follow_up):
        workspace = await factory_workspaces.start_review(binding.workspace_id, brief)
        if workspace.state == "reviewing":  # else the last approval still holds, and its round stays the latest
            await asyncio.to_thread(workspace_reviews.record_start, pool, binding.workspace_id, thread_id)
        await asyncio.to_thread(workspace_follow_up_store.store_review_rounds, pool, thread_id, number)
        await workspace_follow_up_store.move_follow_up(pool, thread_id, "starting", "reviewing")
    return number


async def report_fixes(pool: ConnectionPool, thread_id: str, fix: ReviewFix) -> None:
    """Store what the agent made of its latest review's findings; `NoReviewToAnswer` when they are not the ones it names."""
    binding = await _require_binding(pool, thread_id)
    await asyncio.to_thread(workspace_reviews.record_fix, pool, binding.workspace_id, fix)


async def store_changelog(pool: ConnectionPool, thread_id: str, text: str) -> None:
    """Hand the agent's changelog entry to the factory for the coming merge; a failure is logged, never in the merge's way."""
    if not text.strip():
        return
    binding = await _require_binding(pool, thread_id)
    await _store_wording(binding.workspace_id, text=text)


async def _store_wording(workspace_id: str, *, text: str | None = None, author_thread_id: str | None = None) -> None:
    try:
        await factory_workspaces.store_changelog(workspace_id, text=text, author_thread_id=author_thread_id)
    except (FactoryCallError, FactoryPluginMissing):
        log.exception("Storing the wording of workspace %s's landing failed", workspace_id)


async def merge_after_review(pool: ConnectionPool, thread_id: str, turn: str, review: PendingFollowUp) -> bool:
    """Land the workspace *review* approved, with its gates, once *turn* completed and every bound session is idle.

    False when the merge was held.
    """
    merge = PendingFollowUp(
        kind="fix",
        attempt=None,
        step="waiting",
        turn=turn,
        after_merge=review.after_merge,
        new_worktree=review.new_worktree,
    )
    return await asyncio.to_thread(workspace_follow_up_store.replace_told_review, pool, thread_id, merge)


async def merge_now(pool: ConnectionPool, thread_id: str, *, skips_gates: bool = True) -> None:
    """Land without review once the agent's running turn completed and every bound session is idle; with its gates to try a
    failed merge again.

    `FollowUpPending` while something is pending.
    """
    await _require_landable(pool, thread_id)
    turn = await engine.latest_turn(thread_id)
    follow_up = PendingFollowUp(kind="fix", attempt=None, step="waiting", turn=turn, skips_gates=skips_gates)
    await asyncio.to_thread(workspace_follow_up_store.insert_follow_up, pool, thread_id, follow_up)


async def _require_landable(pool: ConnectionPool, thread_id: str) -> None:
    workspace = await running_workspace_of(pool, thread_id)
    if workspace is None:
        raise NoThreadWorkspace(thread_id)
    if workspace.state not in LANDABLE_STATES:
        raise WorkspaceBusy(workspace)


async def pause_merge(pool: ConnectionPool, thread_id: str) -> bool:
    """Keep a scheduled merge from starting while a user's message is sent; whether a merge is to follow by itself.

    `resume_merge` must follow, both under the thread's continuation lock. `MergeUnderway` when the merge started meanwhile.
    """
    follow_up = await asyncio.to_thread(workspace_follow_up_store.pause_waiting_merge, pool, thread_id, MAX_REVIEWS)
    if follow_up is None:
        return False
    if follow_up.kind == "fix" and follow_up.step in ("starting", "landing"):
        raise MergeUnderway
    return not follow_up.is_merge_called_off


async def hold_merge(pool: ConnectionPool, thread_id: str) -> None:
    """The user objects: no merge follows by itself, a running review goes on; `NoMergePending` when there is none to hold."""
    if not await asyncio.to_thread(workspace_follow_up_store.call_off_merge, pool, thread_id):
        raise NoMergePending
    await tell(pool, thread_id, "The merge is on hold. Ask for it again once it should go on.")


async def lift_hold(pool: ConnectionPool, thread_id: str) -> None:
    """The user wants the held merge after all: it follows the running review again; `NoHeldMerge` when none runs with a hold."""
    if not await asyncio.to_thread(workspace_follow_up_store.reinstate_merge, pool, thread_id):
        raise NoHeldMerge
    await tell(pool, thread_id, "The merge is no longer on hold: it follows once the review approved.")


async def land(pool: ConnectionPool, thread_id: str, *, skips_gates: bool = True) -> ThreadWorkspace | None:
    """Land the thread's workspace without review for a click and have the landing watched; with its gates to try a failed one
    again.

    The answer is the workspace in state `landing`, or with the merge pending while a bound session works or the engine does
    not say. `FollowUpPending` while a review or merge is under way.
    """
    binding = await _require_binding(pool, thread_id)
    await _refuse_while_following_up(pool, binding)
    if _works_in_folder(await engine.get_thread(thread_id)):
        await merge_now(pool, thread_id, skips_gates=skips_gates)
        return await running_workspace_of(pool, thread_id)
    await _require_landable(pool, thread_id)
    follow_up = PendingFollowUp(kind="fix", attempt=None, step="waiting", skips_gates=skips_gates)
    async with _starting_follow_up(pool, thread_id, follow_up):
        landing = await try_landing(pool, thread_id, follow_up)
    return landing or await running_workspace_of(pool, thread_id)


@asynccontextmanager
async def _starting_follow_up(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> AsyncIterator[None]:
    """Store *follow_up* and hold its lock while the body starts its job; a body that fails leaves nothing pending."""
    async with workspace_follow_up_store.follow_up_lock(pool, thread_id) as is_locked:
        if not is_locked:
            raise FollowUpPending
        await asyncio.to_thread(workspace_follow_up_store.insert_follow_up, pool, thread_id, follow_up)
        try:
            yield
        except Exception:
            await workspace_follow_up_store.end_follow_up(pool, thread_id)
            raise


async def try_landing(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> ThreadWorkspace | None:
    """Start the landing of *follow_up*, pending in step `waiting`; None when it stays pending or was changed meanwhile.

    It stays pending while the folder is in use, a bound session works or the factory answers `busy`.
    """
    binding = await _require_binding(pool, thread_id)
    async with workspace_follow_up_store.folder_lock(pool, binding.workspace_id) as is_locked:
        if not is_locked or not await are_sessions_idle(pool, thread_id):
            return None
        if not await asyncio.to_thread(workspace_follow_up_store.claim_landing, pool, thread_id, follow_up.turn):
            return None
        # The landing asks this thread for the commit message and entry nobody wrote yet.
        await _store_wording(binding.workspace_id, author_thread_id=thread_id)
        try:
            landing = await factory_workspaces.land_workspace(binding.workspace_id, skips_gates=follow_up.skips_gates)
        except FactoryBusy:
            await workspace_follow_up_store.move_follow_up(pool, thread_id, "starting", "waiting")
            return None
        await workspace_follow_up_store.move_follow_up(pool, thread_id, "starting", "landing")
        return await _reconciled(pool, thread_id, _thread_workspace(landing))


async def are_sessions_idle(pool: ConnectionPool, thread_id: str) -> bool:
    """Whether no session bound to the thread's workspace works; also False while the engine does not answer."""
    binding = await _require_binding(pool, thread_id)
    try:
        return not await working_sessions(pool, binding.workspace_id)
    except engine.EngineUnavailable:
        return False


async def working_sessions(pool: ConnectionPool, workspace_id: str) -> list[WorkingSession]:
    """The sessions that work in the workspace's folder now, oldest first; a reading one or one the engine lost does not."""
    thread_ids = await asyncio.to_thread(_bound_thread_ids, pool, workspace_id)
    summaries = await asyncio.gather(*(_working_summary(thread_id) for thread_id in thread_ids))
    working = [summary for summary in summaries if summary is not None]
    if not working:
        return []
    working_ids = [summary.thread_id for summary in working]
    side_question_ids = await asyncio.to_thread(thread_owners.side_questions_among, pool, working_ids)
    return [
        WorkingSession(thread_id=summary.thread_id, title=summary.title, is_side_question=summary.thread_id in side_question_ids)
        for summary in working
    ]


async def _working_summary(thread_id: str) -> engine.ThreadSummary | None:
    try:
        summary = await engine.get_thread(thread_id)
    except engine.ThreadNotFound:
        return None
    return summary if _works_in_folder(summary) else None


def _works_in_folder(thread: engine.ThreadSummary) -> bool:
    return thread.status not in engine.TURN_STARTING_STATUSES and not thread.is_read_only


async def as_shown(pool: ConnectionPool, workspace: ThreadWorkspace) -> ThreadWorkspace:
    """*workspace* for the UI, with what is known elsewhere: uncommitted and unmerged work, the sessions at work, the
    progress of its gates and its reviews."""
    progress = await asyncio.to_thread(factory_workspaces.gate_progress, workspace)
    rounds = await workspace_reviews.shown_rounds(pool, workspace.id, workspace.review)
    workspace = workspace.model_copy(update={"gate_progress": progress, "review_rounds": rounds})
    if workspace.is_ended:
        return workspace.model_copy(update={"has_unmerged_work": await asyncio.to_thread(_has_unmerged_work, workspace)})
    has_changes = await asyncio.to_thread(_has_uncommitted_changes, workspace)
    # Uncommitted files are unmerged by themselves: git is asked only once.
    is_unmerged = has_changes or await asyncio.to_thread(_has_unmerged_work, workspace)
    update = {"has_uncommitted_changes": has_changes, "has_unmerged_work": is_unmerged}
    return await _with_working_sessions(pool, workspace.model_copy(update=update))


def _has_unmerged_work(workspace: ThreadWorkspace) -> bool:
    try:
        return bool(branches_with_unmerged_work(Path(workspace.repo), [(workspace.branch, workspace.target)]))
    except (GitError, OSError, UnicodeDecodeError) as exc:  # e.g. the repository was moved
        log.warning("The unmerged work of workspace %s is not shown: %s", workspace.id, exc)
        return False


def _has_uncommitted_changes(workspace: ThreadWorkspace) -> bool:
    """Read from git on every call: the factory's answer is remembered, and an edited file does not renew it."""
    if workspace.path is None:
        return False
    try:
        return git_text(Path(workspace.path), "status", "--porcelain", "--untracked-files=normal") != ""
    except GitError as exc:  # e.g. the folder was freed meanwhile
        log.warning("The uncommitted changes of workspace %s are not shown: %s", workspace.id, exc)
        return False


def unmerged_threads(pool: ConnectionPool) -> set[str]:
    """The threads whose own workspace holds work its target lacks; asks git, not the factory.

    - An ended workspace counts by its branch: a landing keeps the branch when it holds edits made meanwhile
    - In a repository git cannot read, every workspace that did not land counts: work is rather shown than missed
    """
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT repo, thread_id, branch, target, ended_state IS NOT DISTINCT FROM 'landed'"
            " FROM thread_workspaces WHERE is_opener"
        ).fetchall()
    by_repo: defaultdict[str, list[tuple[str, str, str, bool]]] = defaultdict(list)
    for repo, *work in rows:
        by_repo[repo].append(tuple(work))
    unmerged = set()
    for repo, works in by_repo.items():
        try:
            branches = branches_with_unmerged_work(Path(repo), [(branch, target) for _, branch, target, _ in works])
        except (GitError, OSError, UnicodeDecodeError) as exc:  # e.g. the repository was moved, a name is not UTF-8
            log.warning("The unmerged work in %s is not known: %s", repo, exc)
            unmerged |= {thread_id for thread_id, _, _, is_landed in works if not is_landed}
            continue
        unmerged |= {thread_id for thread_id, branch, _, _ in works if branch in branches}
    return unmerged


async def _with_working_sessions(pool: ConnectionPool, workspace: ThreadWorkspace) -> ThreadWorkspace:
    """*workspace* whose follow-up names the sessions that work now, none while the engine does not answer."""
    if workspace.follow_up is None:
        return workspace
    try:
        waits_for = await working_sessions(pool, workspace.id)
    except engine.EngineUnavailable as exc:  # the workspace itself is known, and a pending merge just waits
        log.warning("The sessions at work in workspace %s are not shown: %s", workspace.id, exc)
        return workspace
    return workspace.model_copy(update={"follow_up": workspace.follow_up.model_copy(update={"waits_for": waits_for})})


async def rename(pool: ConnectionPool, thread_id: str, branch: str) -> ThreadWorkspace:
    """Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one."""
    binding = await _require_binding(pool, thread_id)
    workspace = _thread_workspace(await factory_workspaces.rename_workspace(binding.workspace_id, branch))
    await asyncio.to_thread(_store_branch, pool, workspace.id, workspace.branch)
    if not workspace.is_ended:
        preview = await asyncio.to_thread(workspace_preview.status, workspace.id)
        await asyncio.to_thread(_write_context_file, workspace, preview)
    return await _reconciled(pool, thread_id, workspace)


async def release_opened(pool: ConnectionPool, thread_id: str) -> None:
    """Release the workspace the thread was opened for, forget its preview and drop its context file.

    A running turn of the thread is interrupted first. `SessionsAtWork`, with nothing changed, while another bound session
    works, or when the interrupted turn does not end. Nothing for any other thread.
    """
    binding = await asyncio.to_thread(_binding_of, pool, thread_id)
    if binding is None or not binding.is_opener:
        return
    workspace = await workspace_of(pool, thread_id)
    if workspace is None or workspace.path is None:  # reading its end forgot its preview and context file
        return
    async with workspace_follow_up_store.awaited_folder_lock(pool, workspace.id) as is_locked:
        if not is_locked:
            raise WorkspaceEnded("This session's folder is in use. Try again in a moment.")
        await _end_only_own_turn(pool, thread_id, workspace.id)
        released = _thread_workspace(await _release_once_free(workspace.id))
        await _reconciled(pool, thread_id, released)
    _context_file_of(workspace.id).unlink(missing_ok=True)


async def _end_only_own_turn(pool: ConnectionPool, thread_id: str, workspace_id: str) -> None:
    """Interrupt the thread's turn, if any, and wait for its end; `SessionsAtWork` while another session works."""
    working = await working_sessions(pool, workspace_id)
    others = [session for session in working if session.thread_id != thread_id]
    if others:
        raise SessionsAtWork(others)
    if not working:
        return
    await engine.interrupt(thread_id)
    deadline = time.monotonic() + TURN_END_WAIT_SECONDS
    while still_working := await working_sessions(pool, workspace_id):
        if time.monotonic() >= deadline:
            raise SessionsAtWork(still_working)
        await asyncio.sleep(_TURN_END_RETRY_SECONDS)


async def _release_once_free(workspace_id: str) -> Workspace:
    """Release the workspace, tried again while busy: the factory can still see a turn a moment after the engine is idle."""
    deadline = time.monotonic() + TURN_END_WAIT_SECONDS
    while True:
        try:
            return await factory_workspaces.release_workspace(workspace_id)
        except FactoryBusy:
            if time.monotonic() >= deadline:
                raise
        await asyncio.sleep(_TURN_END_RETRY_SECONDS)


async def park(pool: ConnectionPool, resting: RestingWorkspace) -> None:
    """Release a workspace nobody uses and tell its threads; the next message in one goes on with it (`place_for_turn`)."""
    released = _thread_workspace(await factory_workspaces.release_workspace(resting.workspace_id))
    for thread_id in resting.thread_ids:
        await _reconciled(pool, thread_id, released)


async def tell(pool: ConnectionPool, thread_id: str, text: str) -> None:
    """Show *text* to the user as a workspace notice in the thread's transcript."""
    notice = UiPart(call_id=str(uuid4()), tool=NOTICE_TOOL, at=datetime.now(UTC), content=text)
    await asyncio.to_thread(ThreadUiParts(pool).add, thread_id, notice)


async def _refuse_while_following_up(pool: ConnectionPool, binding: _Binding) -> None:
    if await asyncio.to_thread(workspace_follow_up_store.follow_up_of, pool, binding.workspace_id) is not None:
        raise FollowUpPending


async def _require_binding(pool: ConnectionPool, thread_id: str) -> _Binding:
    binding = await asyncio.to_thread(_binding_of, pool, thread_id)
    if binding is None:
        raise NoThreadWorkspace(thread_id)
    return binding


async def _reconciled(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> ThreadWorkspace:
    """*workspace* with its follow-up; the one reader that first sees it ended tells the thread and forgets its preview
    and context."""
    if workspace.state in WORKING_STATES:
        return workspace
    if not workspace.is_ended:
        follow_up = await asyncio.to_thread(workspace_follow_up_store.follow_up_of, pool, workspace.id)
        return workspace.model_copy(update={"follow_up": _shown_follow_up(workspace, follow_up)})
    await _return_to_repository(pool, thread_id, workspace)
    is_first_to_see_end = await asyncio.to_thread(_claim_end, pool, thread_id, workspace)
    if not is_first_to_see_end:
        return workspace
    try:
        await asyncio.to_thread(workspace_preview.forget, workspace.id)
        _context_file_of(workspace.id).unlink(missing_ok=True)
        await tell(pool, thread_id, f"{_end_reason(workspace)} {_way_on(workspace)}")
    except BaseException:
        await asyncio.to_thread(_unclaim_end, pool, thread_id, workspace.id)
        raise
    return workspace


async def _return_to_repository(pool: ConnectionPool, thread_id: str, ended: ThreadWorkspace) -> None:
    """Give the idle thread of an *ended* workspace the repository as its folder: the slot may be another session's by now.

    Every read of the ended workspace tries again until it reads there, so a failure is only logged. The continuation's lock
    and the binding keep a late read from taking the thread out of its fresh workspace, or from under a starting turn.
    """

    def is_to_be_moved(thread: engine.ThreadSummary) -> bool:
        is_reading = thread.is_read_only and thread.cwd == ended.repo
        return not is_reading and thread.status in engine.TURN_STARTING_STATUSES

    try:
        if not is_to_be_moved(await engine.get_thread(thread_id)):
            return
        async with workspace_follow_up_store.continuation_lock(pool, thread_id) as is_locked:
            if not is_locked or (await _require_binding(pool, thread_id)).workspace_id != ended.id:
                return
            thread = await engine.get_thread(thread_id)
            if is_to_be_moved(thread):
                await _read_main_checkout(pool, thread, ended)
    except Exception as exc:  # noqa: BLE001 - the read of the workspace answers either way
        log.warning("Thread %s stays in the folder of its ended workspace for now: %s", thread_id, exc)


def _shown_follow_up(workspace: ThreadWorkspace, stored: PendingFollowUp | None) -> FollowUp | None:
    """What the UI shows of the *stored* follow-up of a workspace that neither lands nor is reviewed."""
    if stored is None or stored.kind != "fix":  # a review that ended shows its result, a planned turn itself
        return None
    if stored.is_scheduled_merge:
        return FollowUp(kind="merge", attempt=None, waits_for=[])
    attempt = stored.attempt
    if stored.step == "landing":  # the landing ended, its outcome is not acted on yet
        has_fixable_failure = workspace.last_land is not None and workspace.last_land.is_fixable
        attempt = stored.next_attempt if has_fixable_failure else None
    return None if attempt is None else FollowUp(kind="fix", attempt=attempt, waits_for=[])


def _end_reason(workspace: ThreadWorkspace) -> str:
    if workspace.state == "landed":
        landing = workspace.last_land
        landed_as = f" as commit {landing.commit}" if landing is not None and landing.commit else ""
        left_behind = f" However, {landing.detail}." if landing is not None and landing.detail else ""
        return f"The work of this session landed on `{workspace.target}`{landed_as}; its workspace has ended.{left_behind}"
    return f"This session's workspace was released; its work stays on branch `{workspace.branch}`."


def _way_on(workspace: ThreadWorkspace) -> str:
    if workspace.state == "landed":
        return "The agent answers from the repository's main checkout now and gets a fresh worktree when you ask for a change."
    return "Your next message continues there."


def _thread_workspace(workspace: Workspace) -> ThreadWorkspace:
    """The factory's *workspace* as a thread's, without follow-up."""
    return ThreadWorkspace.model_validate(workspace.model_dump() | {"follow_up": None})


def _context_file_of(workspace_id: str) -> Path:
    return _context_folder() / f"{workspace_id}.md"


def _context_folder() -> Path:
    return (state_dir() / "thread-workspaces").absolute()


def _write_context_file(workspace: ThreadWorkspace, preview: WorkspacePreview | None) -> Path:
    """Write the context file of the workspace's threads; its absolute path."""
    text = (
        f"This session works in its own git worktree on branch `{workspace.branch}`, "
        f"which lands on `{workspace.target}`; commit your work to that branch."
    )
    if preview is not None:
        text += f" The worktree's app answers at {preview.agent_url}: opening that address with the `browser` tool starts it."
        text += (
            " Before you end a turn that changed what the user sees, leave the browser on the page that shows the change,"
            " with any sample data it needs saved: the user opens that page from there."
        )
    text += (
        "\nStore a commit message the user agrees on in the chat with"
        f" `{factory_workspaces.commit_message_command(workspace.id)}`"
        " (title at most 72 characters, blank line before the optional body, no tabs);"
        " without one it is written automatically."
    )
    context_file = _context_file_of(workspace.id)
    context_file.parent.mkdir(parents=True, exist_ok=True)
    context_file.write_text(text + "\n", encoding="utf-8")
    return context_file


def _insert_binding(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> None:
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO thread_workspaces (thread_id, workspace_id, is_opener, title, repo, branch, target)"
            " VALUES (%s, %s, true, %s, %s, %s, %s)",
            (thread_id, workspace.id, workspace.title, workspace.repo, workspace.branch, workspace.target),
        )


def _rebind(pool: ConnectionPool, thread_id: str, ended_id: str, workspace: ThreadWorkspace) -> None:
    """Make the thread the opener of *workspace*, with nothing told, in place of the ended one; a planned turn stays pending.

    `WorkspaceEnded` when its row is gone: nothing would ever release a workspace no thread is bound to.
    """
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET workspace_id = %s, is_opener = true, ended_state = NULL, told_conflict = NULL,"
            " continuation_untold = true,"
            " title = %s, repo = %s, branch = %s, target = %s"
            " WHERE thread_id = %s AND workspace_id = %s",
            (workspace.id, workspace.title, workspace.repo, workspace.branch, workspace.target, thread_id, ended_id),
        )
        if cursor.rowcount != 1:
            raise WorkspaceEnded("This session was removed while its fresh workspace was being opened.")
        workspace_follow_up_store.reset_review_rounds(connection, thread_id)


def _is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace_id: str) -> bool:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT continuation_untold FROM thread_workspaces WHERE thread_id = %s AND workspace_id = %s",
            (thread_id, workspace_id),
        ).fetchone()
    return row is not None and row[0]


def _mark_continuation_told(pool: ConnectionPool, thread_id: str, workspace_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET continuation_untold = false WHERE thread_id = %s AND workspace_id = %s",
            (thread_id, workspace_id),
        )


def _told_reading(pool: ConnectionPool, thread_id: str) -> str | None:
    with pool.connection() as connection:
        row = connection.execute("SELECT told_reading FROM thread_workspaces WHERE thread_id = %s", (thread_id,)).fetchone()
    return None if row is None else row[0]


def _store_told_reading(pool: ConnectionPool, thread_id: str, state: str | None) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET told_reading = %s WHERE thread_id = %s", (state, thread_id))


def _copy_binding(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO thread_workspaces"
            " (thread_id, workspace_id, is_opener, ended_state, continuation_untold, title, repo, branch, target)"
            " SELECT %s, workspace_id, false, ended_state, continuation_untold, title, repo, branch, target"
            " FROM thread_workspaces WHERE thread_id = %s",
            (thread_id, parent_thread_id),
        )


def _store_branch(pool: ConnectionPool, workspace_id: str, branch: str) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET branch = %s WHERE workspace_id = %s", (branch, workspace_id))


def _binding_of(pool: ConnectionPool, thread_id: str) -> _Binding | None:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT workspace_id, is_opener, title, repo, branch, target FROM thread_workspaces WHERE thread_id = %s",
            (thread_id,),
        ).fetchone()
    return None if row is None else _Binding(*row)


def _is_bound_to_open(pool: ConnectionPool, thread_id: str, workspace_id: str) -> bool:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT 1 FROM thread_workspaces WHERE thread_id = %s AND workspace_id = %s AND ended_state IS NULL",
            (thread_id, workspace_id),
        ).fetchone()
    return row is not None


def _bound_thread_ids(pool: ConnectionPool, workspace_id: str) -> list[str]:
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT thread_id FROM thread_workspaces WHERE workspace_id = %s ORDER BY created_at, thread_id", (workspace_id,)
        ).fetchall()
    return [row[0] for row in rows]


def _claim_end(pool: ConnectionPool, thread_id: str, ended: ThreadWorkspace) -> bool:
    """Record that the thread learns its workspace ended; whether this call was the first to.

    Its follow-up ends too, but one whose agent is to be woken after the landing becomes that turn.

    Not for a thread that was moved to another workspace since *ended* was read.
    """
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET ended_state = %s"
            " WHERE thread_id = %s AND workspace_id = %s AND ended_state IS NULL",
            (ended.state, thread_id, ended.id),
        )
        workspace_follow_up_store.settle_with_ended_workspace(connection, ended.id, is_landed=ended.state == "landed")
    return cursor.rowcount == 1


def _unclaim_end(pool: ConnectionPool, thread_id: str, workspace_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET ended_state = NULL WHERE thread_id = %s AND workspace_id = %s",
            (thread_id, workspace_id),
        )


def _clear_told(pool: ConnectionPool, thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET told_conflict = NULL WHERE thread_id = %s AND told_conflict IS NOT NULL",
            (thread_id,),
        )


def _mark_told(pool: ConnectionPool, thread_id: str, conflict: RecordedConflict) -> bool:
    """Add *conflict*'s files to the ones told of it; whether one was not told yet."""
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT told_conflict FROM thread_workspaces WHERE thread_id = %s FOR UPDATE", (thread_id,)
        ).fetchone()
        if row is None:
            return False
        before = None if row[0] is None else RecordedConflict.model_validate(row[0])
        known = set(conflict.told_files)
        if before is not None and (before.target, before.since) == (conflict.target, conflict.since):
            known.update(before.files)
        told = conflict.model_copy(update={"files": sorted(known.union(conflict.files))})
        connection.execute(
            "UPDATE thread_workspaces SET told_conflict = %s WHERE thread_id = %s",
            (Jsonb(told.model_dump(exclude={"told_files"})), thread_id),
        )
    return not known.issuperset(conflict.files)
