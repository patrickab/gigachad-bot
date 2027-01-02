"""Binds agent threads to factory workspaces: opens, continues and releases them, decides where a thread's next turn runs,
and starts their reviews and merges.

A factory refusal escapes as `FactoryCallError`. Callers check who owns the thread themselves.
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
from lib.factory_client.factory_cli import FactoryCallError, FactoryCliMissing
from lib.factory_client.factory_workspaces import (
    ENDED_STATES,
    LANDABLE_STATES,
    SYNCABLE_STATES,
    WORKING_STATES,
    FactoryBusy,
    NoWorktreeHere,
    UnknownToFactory,
    WorkspaceConflict,
    WorkspaceLanding,
    WorkspaceReview,
)
from lib.factory_client.generated_models import GateProgress, RecordedConflict, Workspace, WorkspaceBase, WorkspaceTargets
from lib.foundation.git import GitError, git_text, remembered_main_checkout
from lib.foundation.git_worktree import LANDED_HISTORY_MERGE, branches_with_unmerged_work
from lib.foundation.upstream import UpstreamContractError
from lib.previews import workspace_preview
from lib.threads import engine, thread_owners, workspace_follow_up_store, workspace_reviews
from lib.threads.thread_configs import ThreadConfigs
from lib.threads.thread_ui_parts import ThreadUiParts, UiPart
from lib.threads.workspace_follow_up_store import MAX_FIX_ATTEMPTS, FollowUpPending, PendingMerge, PendingReview, WorktreeRequest
from lib.threads.workspace_reviews import ReviewRound

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from psycopg_pool import ConnectionPool

    from lib.previews.workspace_preview import WorkspacePreview
    from lib.threads.thread_configs import Deviations
    from lib.threads.workspace_follow_up_store import PendingFollowUp, RestingWorkspace
    from lib.threads.workspace_reviews import FixReport

log = logging.getLogger(__name__)

NOTICE_TOOL = "workspace"

# Review, fix, review, fix, review: then the user decides.
MAX_REVIEWS = 3
REVIEW_REQUEST = (
    "The user clicked Review, fix & merge. Commit open work, then call the `review_fix_merge` tool with a brief of what the "
    "user wanted and which choices were deliberate."
)

# The user's message or harness command, or the backend waking the agent: for work in a worktree or its report after a landing.
TurnStarter = Literal["message", "command", "work", "report"]
# The column `told_reading` holds the `_place_state` the agent was last told, NULL while it never left its first worktree.
# No state equals this one: the agent is told again where it is.
OUTDATED_TOLD_PLACE = "outdated"
TURN_END_WAIT_SECONDS = 10.0
_TURN_END_RETRY_SECONDS = 0.3


class NoThreadWorkspace(Exception):
    """The thread works in no workspace."""


class WorkspaceEnded(Exception):
    """No turn or `!` command can start in the thread now; the message says why."""


class MergeUnderway(WorkspaceEnded):
    """A turn started now would lose its folder to the merge."""

    def __init__(self) -> None:
        super().__init__("The merge is under way. Send your message again once it has ended.")


class SessionBusy(WorkspaceEnded):
    """The same works in a moment, once the session has moved or its running turn ended."""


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
    """A session bound to the workspace that runs a turn, waits in one for an answer, or has a subagent at work."""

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
    - `waits_for`: the sessions that work in the worktree now, the asking one included; empty before `as_shown`
    """

    kind: Literal["merge", "fix"]
    attempt: int | None
    max_attempts: int = MAX_FIX_ATTEMPTS
    waits_for: list[WorkingSession]


class ThreadWorkspace(WorkspaceBase):
    """A thread's factory workspace: its branch, its folder (None once released) and its state.

    These hold their defaults until `as_shown` fills them:

    - `has_uncommitted_changes`: new files count too
    - `has_unmerged_work`: its target lacks commits of its branch or uncommitted files
    - `gate_progress`: how far the gates of its landing or full run are
    - `review_rounds`: the oldest first
    """

    conflict: WorkspaceConflict | None
    last_land: WorkspaceLanding | None
    review: WorkspaceReview | None
    follow_up: FollowUp | None
    has_uncommitted_changes: bool = False
    has_unmerged_work: bool = False
    gate_progress: GateProgress | None = None
    review_rounds: list[ReviewRound] = Field(default=[])

    @property
    def is_ended(self) -> bool:
        return self.state in ENDED_STATES


@dataclass(frozen=True)
class TurnPlace:
    """Where a thread's turn runs: in the worktree of *workspace*, or reading the repository's main checkout.

    - `is_running`: the thread already runs a turn there, which takes in what is sent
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
    folder: Path
    is_read_only: bool


@dataclass(frozen=True)
class OpenedWorkspace:
    """A workspace no thread is bound to yet, with the context file that tells an agent about it."""

    workspace: ThreadWorkspace
    folder: Path
    context_file: Path

    def with_context_file(self, deviations: Deviations) -> Deviations:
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
        """The workspace as this row describes it, for one the factory no longer knows."""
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
    """The branches a new thread in *cwd* can start from, or why it gets no worktree; None outside git or in a submodule."""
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
    """Open a workspace with a prepared preview, which runs nothing yet, and a context file; a failure leaves none open.

    - It forks from and lands on the branch *target*, by default the repository's default branch
    - With *earlier_id* it goes on with that ended workspace: on its branch after a release, afresh after a landing
    - For a repository the factory does not know, or whose sessions work in its main checkout, it answers None, but
      raises when *target* or *earlier_id* is given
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
    """Release a workspace no thread is bound to, with its preview and context file; a failure is only logged."""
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


async def reconciled_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None:
    """Read the thread's workspace from the factory and store what changed there; None when the thread has none.

    The first read after its end tells the user, ends its follow-up and forgets its preview. Reads after the end move the
    idle session to the main checkout.
    """
    binding = await asyncio.to_thread(_binding_of, pool, thread_id)
    if binding is None:
        return None
    try:
        workspace = await factory_workspaces.get_workspace(binding.workspace_id)
    except UnknownToFactory:
        return await _reconciled(pool, thread_id, binding.as_released())
    if workspace.branch != binding.branch:  # renamed through the factory, e.g. by the agent
        await asyncio.to_thread(_store_branch, pool, binding.workspace_id, workspace.branch)
    return await _reconciled(pool, thread_id, _thread_workspace(workspace))


async def running_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None:
    """`reconciled_workspace_of` for an open workspace; `WorkspaceEnded` when it landed or was released."""
    workspace = await reconciled_workspace_of(pool, thread_id)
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
    """Move the thread where its next turn belongs and keep it there while the body starts that turn; None without a workspace.

    - While its merge runs and after the landing it reads the main checkout; work or a pending worktree request gets a landed
      thread a fresh worktree
    - A released workspace is replaced by a fresh one on its branch, but refuses a command
    - A message drops the turn planned after a landing, also when it is refused: the user may object to that work
    - `WorkspaceEnded` when the turn cannot start now
    - With a *message_key* nothing changes before the lock is held and the message is known to be new, else
      `MessageAlreadySent`: an earlier attempt may hold the lock. Without a workspace the caller checks
    """
    if await asyncio.to_thread(_binding_of, pool, thread_id) is None:
        yield None
        return
    if starter == "message" and message_key is None:
        await workspace_follow_up_store.drop_planned_turn(pool, thread_id)
    # Lock order: continuation, then folder. Whoever holds the folder's first may only try the other, never wait for it.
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
    workspace = await reconciled_workspace_of(pool, thread_id)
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
    """Where a `!` command of the thread runs; `WorkspaceEnded` after a release."""
    workspace = await reconciled_workspace_of(pool, thread_id)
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
    return isinstance(follow_up, PendingMerge) and follow_up.is_under_way


async def _read_main_checkout(pool: ConnectionPool, thread: engine.ThreadSummary, workspace: ThreadWorkspace) -> None:
    if thread.cwd != workspace.repo or not thread.is_read_only:
        await engine.move_thread(thread.thread_id, Path(workspace.repo), read_only=True)
    # The engine refuses a turn that names a deleted context file.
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
    """Drop the context files of workspaces from the thread's configuration and add *context_file*."""
    path = None if context_file is None else str(context_file)
    await asyncio.to_thread(ThreadConfigs(pool).replace_context_file, thread_id, str(_context_folder()), path)


@asynccontextmanager
async def folder_for_turn(pool: ConnectionPool, thread_id: str, workspace_id: str) -> AsyncIterator[None]:
    """Keep the workspace from being merged, released or synced while the body starts a turn of the thread in its folder.

    `SessionBusy` when the folder stays in use, `WorkspaceParked` when the thread no longer works there, `MergeUnderway`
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
    """Whether the thread is bound to the workspace and no end of it was noticed yet; does not ask the factory."""
    return await asyncio.to_thread(_is_bound_to_open, pool, thread_id, workspace_id)


@asynccontextmanager
async def kept_in_place(pool: ConnectionPool, thread_id: str) -> AsyncIterator[None]:
    """Keep the thread from being moved or sent to while the body takes a message back; `SessionBusy` when it stays in use."""
    if await asyncio.to_thread(_binding_of, pool, thread_id) is None:
        yield
        return
    async with workspace_follow_up_store.awaited_continuation_lock(pool, thread_id) as is_locked:
        if not is_locked:
            raise SessionBusy("This session is busy, so the message was not taken back. Try again in a moment.")
        yield


async def _continue_in_fresh_workspace(pool: ConnectionPool, thread_id: str, ended: ThreadWorkspace) -> ThreadWorkspace:
    """Open the idle thread a workspace that follows its *ended* one and move it there."""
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

    None when the factory no longer knows the repository or the released workspace.
    """
    repo = Path(ended.repo)
    for target in (ended.target, None):
        with suppress(UnknownToFactory):
            if ended.state == "landed":
                # Without the ended one first: the factory may have forgotten it. Naming it opens one also where new sessions get none.
                with suppress(NoWorktreeHere):
                    if opened := await open_workspace(repo, ended.title, owner, target):
                        return opened
            return await open_workspace(repo, ended.title, owner, target, ended.id)
    return None


async def conflict_to_tell(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> WorkspaceConflict | None:
    """Sync a workspace that is behind or in conflict; the conflict the thread's agent was not told yet, now marked told.

    Call `untell_conflict` when it does not reach the agent. A workspace that is landing or ended is not synced.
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
    """The *recorded* conflict when it names a file the thread's agent was not told of yet, now marked told."""
    if recorded is None:
        await untell_conflict(pool, thread_id)
        return None
    is_new = await asyncio.to_thread(_mark_told, pool, thread_id, recorded)
    return WorkspaceConflict(files=sorted(recorded.files), target=recorded.target) if is_new else None


async def untell_conflict(pool: ConnectionPool, thread_id: str) -> None:
    """Have the agent told again of a conflict: the last one is resolved, or word of it did not reach the agent."""
    await asyncio.to_thread(_clear_told, pool, thread_id)


async def told_conflict_files(pool: ConnectionPool, thread_id: str) -> set[str]:
    """The files of the conflict marked as told to the thread's agent."""
    return await asyncio.to_thread(_told_files, pool, thread_id)


async def is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> bool:
    """Whether the thread's agent still has to learn that it works in *workspace* now, its old worktree gone."""
    return await asyncio.to_thread(_is_continuation_untold, pool, thread_id, workspace.id)


async def mark_folder_told(pool: ConnectionPool, thread_id: str, place: TurnPlace) -> None:
    """Record that the thread's agent got the `folder_note` of *place*."""
    if not place.is_reading:
        await asyncio.to_thread(_mark_continuation_told, pool, thread_id, place.workspace.id)
    await asyncio.to_thread(_store_told_place, pool, thread_id, _place_state(place))


async def forget_told_notes(pool: ConnectionPool, thread_id: str) -> None:
    """Have the agent told again of its folder and of an open conflict: its conversation may have lost these notes."""
    await asyncio.to_thread(_outdate_told_place, pool, thread_id)
    await untell_conflict(pool, thread_id)


@dataclass(frozen=True)
class FolderNote:
    """What the agent is told of the folder its turn runs in, and the line the user sees for it."""

    text: str
    summary: str


async def folder_note(pool: ConnectionPool, thread_id: str, place: TurnPlace | None) -> FolderNote | None:
    """What the agent was not told yet of *place*: that it reads there, or that its worktree is new or back.

    It comes again with every turn until `mark_folder_told`.
    """
    if place is None:
        return None
    workspace = place.workspace
    told_place = await asyncio.to_thread(_told_place, pool, thread_id)
    if place.is_reading:
        if told_place == _place_state(place):
            return None
        return FolderNote(reading_message(place), "Reads the main checkout")
    if await is_continuation_untold(pool, thread_id, workspace):
        return FolderNote(continuation_message(workspace), f"New worktree on {workspace.branch}")
    if told_place == OUTDATED_TOLD_PLACE:
        return FolderNote(f"{returned_message(workspace)} {OTHER_WORKTREES_WARNING}", f"Works in the worktree on {workspace.branch}")
    # Also when an earlier move back was not told
    is_told_otherwise = told_place is not None and told_place != _place_state(place)
    if place.is_moved_back or is_told_otherwise:
        return FolderNote(returned_message(workspace), f"Back in the worktree on {workspace.branch}")
    return None


@asynccontextmanager
async def with_folder_note(
    pool: ConnectionPool, thread_id: str, place: TurnPlace | None, text: str
) -> AsyncIterator[str]:
    """*text* after the `folder_note` of *place*, for the body to give to the agent; told unless the body raises."""
    note = await folder_note(pool, thread_id, place)
    if place is None or note is None:
        yield text
        return
    yield f"{note.text}\n\n{text}"
    await mark_folder_told(pool, thread_id, place)


def _place_state(place: TurnPlace) -> str:
    if not place.is_reading:
        return f"{place.workspace.id}:working"
    return f"{place.workspace.id}:{'merging' if place.is_merging else place.workspace.state}"


def continuation_message(workspace: ThreadWorkspace) -> str:
    return (
        f"Your old worktree is gone, never use its path: another session may work there. You now work in `{workspace.path}` on "
        f"branch `{workspace.branch}`, which lands on `{workspace.target}` and holds this session's committed work. Ignored files and "
        "processes were not kept. Read files again before you edit them."
    )


# The removed turn may have held the `continuation_message`, so the conversation may name only the old worktree.
OTHER_WORKTREES_WARNING = (
    "Never use the path of any other worktree this conversation names: it is gone, and another session may work there. "
    "Its ignored files and processes were not kept."
)


def returned_message(workspace: ThreadWorkspace) -> str:
    return (
        f"You are back in your worktree `{workspace.path}` on branch `{workspace.branch}`, which lands on `{workspace.target}`, "
        "and can change files. Read files again before you edit them."
    )


def reading_message(place: TurnPlace) -> str:
    workspace = place.workspace
    if place.is_merging:
        work = "This session's work is still merging, without you: the checkout lacks it so far."
    elif workspace.state == "landed":
        work = f"This session's work landed on `{workspace.target}`."
    else:
        work = f"This session's work is not merged: it is on branch `{workspace.branch}`."
    return f"You now read the main checkout `{workspace.repo}` and cannot change it. {work} For a change call `request_worktree`."


def conflict_message(conflict: WorkspaceConflict) -> str:
    files = ", ".join(f"`{file}`" for file in conflict.files)
    return (
        f"This worktree conflicts with `{conflict.target}` in {files}. "
        "Resolve the conflict markers in these files and commit before you continue. If there are none, commit your work, run "
        f"`{LANDED_HISTORY_MERGE} {conflict.target}` in this worktree and resolve what it reports."
    )


async def request_review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace:
    """Ask the thread's agent to start the review of its open workspace, moved back there when it was reading.

    `SessionBusy` during a reading turn, which cannot commit open work, or while the session is being moved or sent to.
    """
    binding = await _require_binding(pool, thread_id)
    await _refuse_while_following_up(pool, binding)
    workspace = await reconciled_workspace_of(pool, thread_id)
    if workspace is None:
        raise NoThreadWorkspace(thread_id)
    if workspace.state != "open":
        raise WorkspaceBusy(workspace)
    in_folder = folder_for_turn(pool, thread_id, workspace.id)
    async with in_folder, worktree_for_agent(pool, thread_id, workspace) as place:
        if place is None:
            raise SessionBusy("This session is busy. Try again in a moment, or once its running turn has ended.")
        await asyncio.to_thread(workspace_follow_up_store.store_review_rounds, pool, thread_id, 0)
        async with with_folder_note(pool, thread_id, place, REVIEW_REQUEST) as text:
            await engine.inject(thread_id, text, "Review requested")
    return workspace


async def request_worktree(pool: ConnectionPool, thread_id: str, task: str) -> None:
    """Have the reading thread's agent woken in a worktree with *task* once its turn ended; replaces an earlier request.

    `NotReading` when it can change files where it is.
    """
    await _require_binding(pool, thread_id)
    if not (await engine.get_thread(thread_id)).is_read_only:
        raise NotReading
    await asyncio.to_thread(workspace_follow_up_store.store_worktree_request, pool, thread_id, WorktreeRequest(task=task))


async def start_review(
    pool: ConnectionPool, thread_id: str, brief: str, after_merge: str = "", *, new_worktree: bool = False
) -> int:
    """Start a review whose result the agent gets, and which merges once it approved; its number.

    After the landing the agent is woken with its notes *after_merge*: to go on in a fresh worktree with *new_worktree*, else
    to report from the main checkout. `ReviewLimitReached` after `MAX_REVIEWS` since the user last had a say,
    `DisputeUndecided` while the user has to decide on a finding of the last one.
    """
    binding = await _require_binding(pool, thread_id)
    number = await asyncio.to_thread(workspace_follow_up_store.review_rounds, pool, thread_id) + 1
    if number > MAX_REVIEWS:
        raise ReviewLimitReached
    earlier = await asyncio.to_thread(workspace_reviews.findings_to_settle, pool, binding.workspace_id)
    follow_up = PendingReview(
        request_id=str(uuid4()), review_number=number, wake_notes=after_merge, wakes_in_new_worktree=new_worktree
    )
    async with _starting_follow_up(pool, thread_id, follow_up):
        workspace = await factory_workspaces.start_review(binding.workspace_id, brief, earlier)
        if workspace.state == "reviewing":  # else the last approval still holds, and its round stays the latest
            await asyncio.to_thread(workspace_reviews.record_start, pool, binding.workspace_id, thread_id)
        await asyncio.to_thread(workspace_follow_up_store.store_review_rounds, pool, thread_id, number)
        await workspace_follow_up_store.drop_failed_merge_plan(pool, thread_id)  # the review brings its own
        await workspace_follow_up_store.move_follow_up(pool, thread_id, "starting", "reviewing")
    return number


async def report_fixes(pool: ConnectionPool, thread_id: str, report: FixReport) -> None:
    """Store what became of the latest review's findings; `NoReviewToAnswer` when they are not the ones *report* names."""
    binding = await _require_binding(pool, thread_id)
    await asyncio.to_thread(workspace_reviews.record_fix, pool, binding.workspace_id, thread_id, report)


async def store_changelog(pool: ConnectionPool, thread_id: str, text: str) -> None:
    """Hand the agent's changelog entry to the factory for the coming merge; a factory failure is only logged."""
    if not text.strip():
        return
    binding = await _require_binding(pool, thread_id)
    await _store_wording(binding.workspace_id, text=text)


async def _store_wording(workspace_id: str, *, text: str | None = None, author_thread_id: str | None = None) -> None:
    try:
        await factory_workspaces.store_changelog(workspace_id, text=text, author_thread_id=author_thread_id)
    except (FactoryCallError, FactoryCliMissing):
        log.exception("Storing the wording of workspace %s's landing failed", workspace_id)


async def merge_after_review(pool: ConnectionPool, thread_id: str, turn: str, review: PendingReview) -> bool:
    """Schedule the merge *review* approved, with its gates, for when *turn* completed and no session works in the worktree.

    False when the merge was held.
    """
    merge = PendingMerge(turn=turn, wake_notes=review.wake_notes, wakes_in_new_worktree=review.wakes_in_new_worktree)
    return await asyncio.to_thread(workspace_follow_up_store.replace_told_review, pool, thread_id, merge)


async def merge_now(pool: ConnectionPool, thread_id: str, *, skips_gates: bool = True) -> None:
    """Schedule a merge without review for when the agent's turn completed and no session works in the worktree."""
    await _require_landable(pool, thread_id)
    turn = await engine.latest_turn(thread_id)
    follow_up = PendingMerge(turn=turn, skips_gates=skips_gates)
    await asyncio.to_thread(workspace_follow_up_store.insert_follow_up, pool, thread_id, follow_up)


async def _require_landable(pool: ConnectionPool, thread_id: str) -> None:
    workspace = await running_workspace_of(pool, thread_id)
    if workspace is None:
        raise NoThreadWorkspace(thread_id)
    if workspace.state not in LANDABLE_STATES:
        raise WorkspaceBusy(workspace)


async def pause_merge(pool: ConnectionPool, thread_id: str) -> bool:
    """Keep a scheduled merge from starting until `resume_merge`; whether a merge is to follow by itself.

    Hold the thread's continuation lock over both: a paused merge without it counts as abandoned by a dead worker.
    `MergeUnderway` when the merge started already.
    """
    follow_up = await asyncio.to_thread(workspace_follow_up_store.pause_waiting_merge, pool, thread_id, MAX_REVIEWS)
    if follow_up is None:
        return False
    if isinstance(follow_up, PendingMerge) and follow_up.is_under_way:
        raise MergeUnderway
    return not (isinstance(follow_up, PendingReview) and follow_up.is_merge_called_off)


async def hold_merge(pool: ConnectionPool, thread_id: str) -> None:
    """Call off the merge that would follow by itself; a running review goes on."""
    if not await asyncio.to_thread(workspace_follow_up_store.call_off_merge, pool, thread_id):
        raise NoMergePending
    await tell(pool, thread_id, "The merge is on hold. Ask for it again once it should go on.")


async def lift_hold(pool: ConnectionPool, thread_id: str) -> None:
    """Have the held merge follow the running review again."""
    if not await asyncio.to_thread(workspace_follow_up_store.reinstate_merge, pool, thread_id):
        raise NoHeldMerge
    await tell(pool, thread_id, "The merge is no longer on hold: it follows once the review approved.")


async def land(pool: ConnectionPool, thread_id: str, *, skips_gates: bool = True) -> ThreadWorkspace | None:
    """Land the thread's workspace without review, at once or as soon as no session works in the worktree.

    The answer is the workspace in state `landing`, or with the merge pending.
    """
    binding = await _require_binding(pool, thread_id)
    await _refuse_while_following_up(pool, binding)
    if _works_in_folder(await engine.get_thread(thread_id)):
        await merge_now(pool, thread_id, skips_gates=skips_gates)
        return await running_workspace_of(pool, thread_id)
    await _require_landable(pool, thread_id)
    follow_up = PendingMerge(skips_gates=skips_gates)
    async with _starting_follow_up(pool, thread_id, follow_up):
        landing = await try_landing(pool, thread_id, follow_up)
    return landing or await running_workspace_of(pool, thread_id)


@asynccontextmanager
async def _starting_follow_up(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> AsyncIterator[None]:
    """Store *follow_up* and lock it while the body starts its job; a body that fails leaves nothing pending."""
    async with workspace_follow_up_store.follow_up_lock(pool, thread_id) as is_locked:
        if not is_locked:
            raise FollowUpPending
        await asyncio.to_thread(workspace_follow_up_store.insert_follow_up, pool, thread_id, follow_up)
        try:
            yield
        except Exception:
            await workspace_follow_up_store.end_follow_up(pool, thread_id)
            raise


async def try_landing(pool: ConnectionPool, thread_id: str, follow_up: PendingMerge) -> ThreadWorkspace | None:
    """Start the landing of *follow_up*, pending in step `waiting`; None when it was changed meanwhile or stays pending.

    It stays pending while the folder is in use, a session works there or the factory is busy.
    """
    binding = await _require_binding(pool, thread_id)
    async with workspace_follow_up_store.folder_lock(pool, binding.workspace_id) as is_locked:
        if not is_locked or not await are_sessions_idle(pool, thread_id):
            return None
        if not await asyncio.to_thread(workspace_follow_up_store.claim_landing, pool, thread_id, follow_up.turn):
            return None
        # The landing asks this thread for the commit message and changelog entry nobody wrote yet.
        await _store_wording(binding.workspace_id, author_thread_id=thread_id)
        try:
            landing = await factory_workspaces.land_workspace(binding.workspace_id, skips_gates=follow_up.skips_gates)
        except FactoryBusy:
            await workspace_follow_up_store.move_follow_up(pool, thread_id, "starting", "waiting")
            return None
        await workspace_follow_up_store.move_follow_up(pool, thread_id, "starting", "landing")
        return await _reconciled(pool, thread_id, _thread_workspace(landing))


async def are_sessions_idle(pool: ConnectionPool, thread_id: str) -> bool:
    """Whether no session works in the thread's worktree; also False while the engine does not answer."""
    binding = await _require_binding(pool, thread_id)
    try:
        return not await working_sessions(pool, binding.workspace_id)
    except engine.EngineUnavailable:
        return False


async def working_sessions(pool: ConnectionPool, workspace_id: str) -> list[WorkingSession]:
    """The sessions with a turn or a subagent in the workspace's folder now, oldest first; reading ones are left out."""
    thread_ids = await asyncio.to_thread(_bound_thread_ids, pool, workspace_id)
    if not thread_ids:
        return []
    # Read first: a subagent that ends meanwhile wakes its thread, whose turn the summaries then show.
    with_subagents = await engine.threads_with_subagents()
    summaries = await asyncio.gather(*(_working_summary(thread_id, with_subagents) for thread_id in thread_ids))
    working = [summary for summary in summaries if summary is not None]
    if not working:
        return []
    working_ids = [summary.thread_id for summary in working]
    side_question_ids = await asyncio.to_thread(thread_owners.side_questions_among, pool, working_ids)
    return [
        WorkingSession(thread_id=summary.thread_id, title=summary.title, is_side_question=summary.thread_id in side_question_ids)
        for summary in working
    ]


async def _working_summary(thread_id: str, with_subagents: set[str]) -> engine.ThreadSummary | None:
    try:
        summary = await engine.get_thread(thread_id)
    except engine.ThreadNotFound:
        return None
    has_subagent_in_folder = thread_id in with_subagents and not summary.is_read_only
    return summary if _works_in_folder(summary) or has_subagent_in_folder else None


def _works_in_folder(thread: engine.ThreadSummary) -> bool:
    return thread.status not in engine.TURN_STARTING_STATUSES and not thread.is_read_only


async def as_shown(pool: ConnectionPool, workspace: ThreadWorkspace) -> ThreadWorkspace:
    """*workspace* for the UI, with the fields filled that `reconciled_workspace_of` leaves at their defaults."""
    progress = await asyncio.to_thread(factory_workspaces.gate_progress, workspace)
    rounds = await workspace_reviews.shown_rounds(pool, workspace.id, Path(workspace.repo), workspace.review)
    workspace = workspace.model_copy(update={"gate_progress": progress, "review_rounds": rounds})
    if workspace.is_ended:
        return workspace.model_copy(update={"has_unmerged_work": await asyncio.to_thread(_has_unmerged_work, workspace)})
    has_changes = await asyncio.to_thread(_has_uncommitted_changes, workspace)
    is_unmerged = has_changes or await asyncio.to_thread(_has_unmerged_work, workspace)
    update = {"has_uncommitted_changes": has_changes, "has_unmerged_work": is_unmerged}
    return await _with_working_sessions(pool, workspace.model_copy(update=update))


def _has_unmerged_work(workspace: ThreadWorkspace) -> bool:
    try:
        return bool(branches_with_unmerged_work(Path(workspace.repo), [(workspace.branch, workspace.target)]))
    except (GitError, OSError, UnicodeDecodeError) as exc:  # e.g. the repository was moved
        log.warning("The unmerged work of workspace %s is not known: %s", workspace.id, exc)
        return workspace.state != "landed"  # as `unmerged_threads` counts it


def _has_uncommitted_changes(workspace: ThreadWorkspace) -> bool:
    if workspace.path is None:
        return False
    try:
        return git_text(Path(workspace.path), "status", "--porcelain", "--untracked-files=normal") != ""
    except GitError as exc:  # e.g. the folder was freed meanwhile
        log.warning("The uncommitted changes of workspace %s are not shown: %s", workspace.id, exc)
        return False


def unmerged_threads(pool: ConnectionPool, thread_ids: list[str]) -> set[str]:
    """Those of *thread_ids* whose own workspace, open or ended, holds commits or uncommitted files its target lacks.

    In a repository git cannot read, every workspace that did not land counts: work is rather shown than missed.
    """
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT repo, thread_id, branch, target, ended_state IS NOT DISTINCT FROM 'landed'"
            " FROM thread_workspaces WHERE is_opener AND thread_id = ANY(%s)",
            (thread_ids,),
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
    if workspace.follow_up is None:
        return workspace
    try:
        waits_for = await working_sessions(pool, workspace.id)
    except engine.EngineUnavailable as exc:
        log.warning("The sessions at work in workspace %s are not shown: %s", workspace.id, exc)
        return workspace
    return workspace.model_copy(update={"follow_up": workspace.follow_up.model_copy(update={"waits_for": waits_for})})


async def rename(pool: ConnectionPool, thread_id: str, branch: str) -> ThreadWorkspace:
    """Rename the branch of the thread's workspace, for every thread bound to it."""
    binding = await _require_binding(pool, thread_id)
    workspace = _thread_workspace(await factory_workspaces.rename_workspace(binding.workspace_id, branch))
    await asyncio.to_thread(_store_branch, pool, workspace.id, workspace.branch)
    if not workspace.is_ended:
        preview = await asyncio.to_thread(workspace_preview.status, workspace.id)
        await asyncio.to_thread(_write_context_file, workspace, preview)
    return await _reconciled(pool, thread_id, workspace)


async def release_opened(pool: ConnectionPool, thread_id: str) -> None:
    """Release the workspace the thread was opened for, with its preview and context file; nothing for any other thread.

    The thread's running turn and its subagents are ended. `SessionsAtWork`, with nothing released, while another session works in the
    worktree or when the interrupted turn does not end.
    """
    binding = await asyncio.to_thread(_binding_of, pool, thread_id)
    if binding is None or not binding.is_opener:
        return
    workspace = await reconciled_workspace_of(pool, thread_id)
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
    """End the thread's turn and subagents, if any, and wait for that; `SessionsAtWork` while another session works."""
    working = await working_sessions(pool, workspace_id)
    others = [session for session in working if session.thread_id != thread_id]
    if others:
        raise SessionsAtWork(others)
    if not working:
        return
    await engine.interrupt(thread_id)
    await engine.cancel_subagents(thread_id)
    deadline = time.monotonic() + TURN_END_WAIT_SECONDS
    while still_working := await working_sessions(pool, workspace_id):
        if time.monotonic() >= deadline:
            raise SessionsAtWork(still_working)
        await asyncio.sleep(_TURN_END_RETRY_SECONDS)


async def _release_once_free(workspace_id: str) -> Workspace:
    """Release the workspace, tried again while the factory still sees the turn that just ended."""
    deadline = time.monotonic() + TURN_END_WAIT_SECONDS
    while True:
        try:
            return await factory_workspaces.release_workspace(workspace_id)
        except FactoryBusy:
            if time.monotonic() >= deadline:
                raise
        await asyncio.sleep(_TURN_END_RETRY_SECONDS)


async def park(pool: ConnectionPool, resting: RestingWorkspace) -> None:
    """Release a workspace nobody uses and tell its threads."""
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
    """*workspace* with its follow-up; once ended, the first read tells the thread and forgets its preview and context."""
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
    """Move the idle thread of an *ended* workspace to the main checkout: another session may use its folder by now.

    A failure is only logged, since every read of the ended workspace tries again.
    """

    def is_to_be_moved(thread: engine.ThreadSummary) -> bool:
        is_reading = thread.is_read_only and thread.cwd == ended.repo
        return not is_reading and thread.status in engine.TURN_STARTING_STATUSES

    try:
        if not is_to_be_moved(await engine.get_thread(thread_id)):
            return
        async with workspace_follow_up_store.continuation_lock(pool, thread_id) as is_locked:
            # A turn is being started, or this read was late and the thread went on in a fresh workspace.
            if not is_locked or (await _require_binding(pool, thread_id)).workspace_id != ended.id:
                return
            thread = await engine.get_thread(thread_id)
            if is_to_be_moved(thread):
                await _read_main_checkout(pool, thread, ended)
    except Exception as exc:  # noqa: BLE001 - the read of the workspace answers either way
        log.warning("Thread %s stays in the folder of its ended workspace for now: %s", thread_id, exc)


def _shown_follow_up(workspace: ThreadWorkspace, stored: PendingFollowUp | None) -> FollowUp | None:
    """What the UI shows of the *stored* follow-up of a workspace that neither lands nor is reviewed."""
    if not isinstance(stored, PendingMerge):  # a review that ended shows its result, a planned turn itself
        return None
    if stored.awaits_first_landing:
        return FollowUp(kind="merge", attempt=None, waits_for=[])
    attempt = stored.fix_attempt
    if stored.step == "landing":  # the landing ended, its outcome is not acted on yet
        has_fixable_failure = workspace.last_land is not None and workspace.last_land.is_fixable
        attempt = stored.next_fix_attempt if has_fixable_failure else None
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
    reshaped = {
        "last_land": None if workspace.last_land is None else WorkspaceLanding.of(workspace.last_land),
        "review": None if workspace.review is None else WorkspaceReview.of(workspace.review),
    }
    return ThreadWorkspace.model_validate(workspace.model_dump() | reshaped | {"follow_up": None})


def _context_file_of(workspace_id: str) -> Path:
    return _context_folder() / f"{workspace_id}.md"


def _context_folder() -> Path:
    return (state_dir() / "thread-workspaces").absolute()


def _write_context_file(workspace: ThreadWorkspace, preview: WorkspacePreview | None) -> Path:
    text = (
        f"This session works in its own git worktree on branch `{workspace.branch}`, "
        f"which lands on `{workspace.target}`; commit your work to that branch."
    )
    if preview is not None:
        text += f" The worktree's app answers at {preview.agent_url}: opening that address with the `browser` tool starts it."
        if preview.copies_data:
            text += (
                f" `open {preview.agent_url} --fresh-data` in that tool restarts it on a new copy of the development"
                " data, which replaces what was entered in the preview."
            )
        text += (
            " Before you end a turn that changed what the user sees, leave the browser on the page that shows the change,"
            " with any sample data it needs saved: the user opens that page from there."
        )
    text += (
        "\nOnce your work is ready, store the message of the commit that lands it with"
        f" `{factory_workspaces.commit_message_command(workspace.id)}`,"
        " and store it anew whenever the work changes: the landing commits exactly this message."
        "\n- Title: `type(scope): summary` of at most 72 characters; name the part and its new behaviour, one idea,"
        " for a reader who knows the codebase but not this chat"
        "\n- Body: 2 to 5 sentences on the problem, the solution and the result, a blank line,"
        " then one `- ` bullet per notable change"
        "\n- No tabs, and no names or IDs of sessions, tasks, plans or reviews"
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
    """Make the thread the opener of *workspace* in place of the ended one; a planned turn stays pending.

    `WorkspaceEnded` when the thread was removed.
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


def _told_place(pool: ConnectionPool, thread_id: str) -> str | None:
    with pool.connection() as connection:
        row = connection.execute("SELECT told_reading FROM thread_workspaces WHERE thread_id = %s", (thread_id,)).fetchone()
    return None if row is None else row[0]


def _store_told_place(pool: ConnectionPool, thread_id: str, state: str) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET told_reading = %s WHERE thread_id = %s", (state, thread_id))


def _outdate_told_place(pool: ConnectionPool, thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET told_reading = %s WHERE thread_id = %s AND told_reading IS NOT NULL",
            (OUTDATED_TOLD_PLACE, thread_id),
        )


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
    """Record the workspace's end for the thread and settle its follow-up; whether this call was the first to.

    False also for a thread that was moved to another workspace since *ended* was read.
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


def _told_files(pool: ConnectionPool, thread_id: str) -> set[str]:
    with pool.connection() as connection:
        row = connection.execute("SELECT told_conflict FROM thread_workspaces WHERE thread_id = %s", (thread_id,)).fetchone()
    return set() if row is None or row[0] is None else set(RecordedConflict.model_validate(row[0]).files)


def _mark_told(pool: ConnectionPool, thread_id: str, conflict: RecordedConflict) -> bool:
    """Add *conflict*'s files to the ones told of it; whether one was not told yet."""
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT told_conflict FROM thread_workspaces WHERE thread_id = %s FOR UPDATE", (thread_id,)
        ).fetchone()
        if row is None:
            return False
        before = None if row[0] is None else RecordedConflict.model_validate(row[0])
        known = set(conflict.told_files or [])
        if before is not None and (before.target, before.since) == (conflict.target, conflict.since):
            known.update(before.files)
        told = conflict.model_copy(update={"files": sorted(known.union(conflict.files))})
        connection.execute(
            "UPDATE thread_workspaces SET told_conflict = %s WHERE thread_id = %s",
            (Jsonb(told.model_dump(exclude={"told_files"})), thread_id),
        )
    return not known.issuperset(conflict.files)
