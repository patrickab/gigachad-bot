"""Which factory workspace an agent thread works in (contract thread-workspaces), and its life from start to end.

- A thread's workspace is the factory's `WorkspaceView` (contract factory-workspaces) in the backend's snake_case,
  reduced to what the UI shows; the factory is reached only through `lib.factory_cli.factory_call`, the preview only
  through `lib.workspace_preview`
- The only writer of `thread_workspaces`: one row per bound thread. Forks and side questions get a row naming the
  same workspace; only the opener's row (`is_opener`) releases it
- Once-only across the production workers, both settled by one conditional UPDATE whose row count picks one winner:
  - the end notice: setting `ended_state` from NULL wins the thread's transcript notice and the preview's `forget`;
    a failure in either resets the claim, so a later read retries. It also drops the workspace's follow-up
  - the conflict message: replacing `told_conflict` by a different conflict wins telling it; a sync without conflict
    clears it, so a resolved conflict that recurs is told again; a send the engine refuses untells it
- A follow-up (contract workspace-follow-ups) is what the backend still does by itself after a click: at most one per
  workspace (a unique index), on the row of the thread that clicked. This module stores it and moves its step by a
  conditional UPDATE that one caller wins; `lib.workspace_follow_ups` decides and runs the steps
  - `follow_up_lock` tells a step at work from one whose worker died: whoever is in a claimed step holds it. All locks
    a process holds share one pooled connection, taken off the event loop, however many steps are at work
  - `land` stores one with every Merge click, to watch the landing; the UI sees it only once a fix is due
- The context file (deviation `contextFiles`) lives under `$XDG_STATE_HOME/gigachad-bot/thread-workspaces/`, outside
  the worktree, one per workspace; forks share it through their copied config record. It is removed only once the
  workspace ended (or never got a thread): the engine reads it at every turn of an open workspace's threads
- A thread whose work landed goes on (`workspace_for_turn`): its next message opens a fresh workspace from the target,
  moves the engine's session into that folder and makes the thread its opener. A fork of a landed thread gets one of its
  own. The binding changes last, so a failure in between leaves the landed one and the next message tries again
  - The agent must learn that its old worktree is gone, for its history is full of paths into it: `continuation_untold`
    is set with the new binding and cleared once a message saying so was sent, so a refused send does not lose the note
  - A released workspace may hold work its target lacks, on its branch: a fresh one would leave it behind, so it refuses
- After a landing the factory runs the full gates on the landed commit (`full_run`, contract workspace-full-run); a factory
  release without them answers no `fullRun`, read as None
- A bound workspace the factory no longer knows (`workspaces.get` answers `not_found`) counts as released, described
  by what the row kept from its opening
- A factory refusal escapes as `lib.factory_cli.FactoryCallError`, except `not_found` on open (no registered
  repository), which answers None; callers check thread ownership themselves
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from psycopg import OperationalError
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ValidationError

from config import state_dir
from lib import engine, factory_cli, thread_owners, workspace_preview
from lib.thread_configs import ThreadConfigs
from lib.thread_ui_parts import ThreadUiParts, UiPart
from lib.upstream import UpstreamContractError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

    from lib.thread_configs import Deviations
    from lib.workspace_preview import WorkspacePreview

log = logging.getLogger(__name__)

WorkspaceState = Literal["open", "conflict", "landing", "reviewing", "landed", "released"]
ENDED_STATES: frozenset[WorkspaceState] = frozenset({"landed", "released"})
# The factory's job already runs: the state says so, whatever follow-up led to it.
WORKING_STATES: frozenset[WorkspaceState] = frozenset({"landing", "reviewing"})
# The factory refuses a sync while landing and after the end.
SYNCABLE_STATES: frozenset[WorkspaceState] = frozenset({"open", "conflict", "reviewing"})
UNREGISTERED_REPOSITORY = "not_found"
UNKNOWN_WORKSPACE = "not_found"
NOTICE_TOOL = "workspace"

# The landing failures the thread's agent is asked to fix.
FIXABLE_REASONS = frozenset({"gates", "conflict"})
MAX_FIX_ATTEMPTS = 2

# brief: `requested` -> `asking` (the message is being sent) -> `waiting` (for its turn) -> `starting` (the review)
# fix: `starting` (the landing) -> `landing` (until it ends) -> `asking` -> `waiting` -> `starting` again
FollowUpStep = Literal["requested", "asking", "waiting", "starting", "landing"]
_LOCK_PREFIX = "workspace_follow_ups."
# Told apart from the thread's follow-up, whose lock takes the bare thread id.
_CONTINUATION_LOCK_SUFFIX = ".continuation"


class NoThreadWorkspace(Exception):
    """The thread works in no workspace."""


class WorkspaceEnded(Exception):
    """The thread's workspace ended and no turn or `!` command can start now; the message says why."""


class FollowUpPending(Exception):
    """The workspace has a pending follow-up: no review or landing starts until it is done."""

    def __init__(self) -> None:
        super().__init__("This workspace is still busy with the last Review or Merge. Wait until that has finished.")


class WorkspaceConflict(BaseModel):
    """The files that conflict with the workspace's target branch."""

    files: list[str]
    target: str


class WorkspaceLanding(BaseModel):
    """The outcome of the workspace's last landing; `reason` and `detail` say why one failed."""

    ok: bool
    commit: str | None
    reason: str | None
    detail: str | None

    @property
    def is_fixable(self) -> bool:
        """The landing failed on something the agent can fix in the worktree."""
        return self.reason in FIXABLE_REASONS


class WorkspaceReview(BaseModel):
    """The workspace's review: running, or done with its verdict and findings; `has_brief`: the agent's brief went with it."""

    state: Literal["running", "done"]
    verdict: Literal["approve", "changes"] | None
    findings: list[str]
    has_brief: bool


class FollowUp(BaseModel):
    """What the backend does next by itself: ask for the review's `brief`, or `fix` a failed landing (`attempt` 1 or 2)."""

    kind: Literal["brief", "fix"]
    attempt: int | None


class PendingFollowUp(FollowUp):
    """A follow-up as stored: how far it got, since when, and the engine turn it waits for.

    A `fix` is stored from the Merge click on; its `attempt` is None until a landing failed.
    """

    step: FollowUpStep
    requested_at: datetime
    turn: str | None = None

    @property
    def next_attempt(self) -> int | None:
        """The attempt a failed landing leads to; None once all are used up."""
        attempt = (self.attempt or 0) + 1
        return attempt if attempt <= MAX_FIX_ATTEMPTS else None


class WorkspaceFixTask(BaseModel):
    """The factory task that repairs the target after a failed full run."""

    id: str
    title: str


class WorkspaceFullRun(BaseModel):
    """The full gates on the landed commit.

    - `state`: `failed` when a gate failed, `error` when the run itself broke, which starts no fix task
    - `failing`: the failed gate's command or what broke
    """

    state: Literal["running", "passed", "failed", "error"]
    failing: str | None
    fix_task: WorkspaceFixTask | None


class ThreadWorkspace(BaseModel):
    """A thread's factory workspace: its branch, its folder (None once released) and its state."""

    id: str
    title: str
    repo: str
    branch: str
    target: str
    path: str | None
    state: WorkspaceState
    behind: int
    conflict: WorkspaceConflict | None
    last_land: WorkspaceLanding | None
    review: WorkspaceReview | None
    follow_up: FollowUp | None
    full_run: WorkspaceFullRun | None = None

    @property
    def is_ended(self) -> bool:
        """The workspace landed or was released: no turn starts in it and it has no preview."""
        return self.state in ENDED_STATES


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


async def open_workspace(cwd: Path, title: str, owner: str) -> OpenedWorkspace | None:
    """Open a workspace for a new thread in *cwd*, select its preview and write its context file.

    None when *cwd* lies in no repository registered with the factory. A failure after the open releases the workspace.
    """
    try:
        view = await factory_cli.factory_call("workspaces.open", {"repo": str(cwd), "title": title, "owner": owner})
    except factory_cli.FactoryCallError as exc:
        if exc.code == UNREGISTERED_REPOSITORY:
            return None
        raise
    workspace = _thread_workspace(view)
    try:
        if workspace.path is None:
            raise UpstreamContractError(f"The factory opened workspace {workspace.id} without a folder")
        folder = Path(workspace.path)
        preview = await asyncio.to_thread(workspace_preview.select, workspace.id, Path(workspace.repo), folder)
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
        await factory_cli.factory_call("workspaces.release", {"id": workspace_id})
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
        view = await factory_cli.factory_call("workspaces.get", {"id": binding.workspace_id})
    except factory_cli.FactoryCallError as exc:
        if exc.code != UNKNOWN_WORKSPACE:
            raise
        return await _reconciled(pool, thread_id, binding.as_released())
    return await _reconciled(pool, thread_id, _thread_workspace(view))


async def running_workspace_of(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None:
    """The thread's workspace, reconciled; None when it has none, `WorkspaceEnded` when it landed or was released."""
    workspace = await workspace_of(pool, thread_id)
    if workspace is None or not workspace.is_ended:
        return workspace
    raise WorkspaceEnded(f"{_end_reason(workspace)} {_way_on(workspace)}")


async def workspace_for_turn(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace | None:
    """The workspace the thread's next turn runs in; None when it has none.

    A landed workspace is replaced by a fresh one; `WorkspaceEnded` for a released one and while a turn still runs.
    """
    workspace = await workspace_of(pool, thread_id)
    if workspace is None or not workspace.is_ended:
        return workspace
    if workspace.state != "landed":
        raise WorkspaceEnded(f"{_end_reason(workspace)} {_way_on(workspace)}")
    async with follow_up_lock(pool, f"{thread_id}{_CONTINUATION_LOCK_SUFFIX}") as is_locked:
        if not is_locked:
            raise WorkspaceEnded("A fresh workspace is being opened for this session. Send again in a moment.")
        binding = await _require_binding(pool, thread_id)
        if binding.workspace_id != workspace.id:  # another send opened it before this one got the lock
            return await workspace_of(pool, thread_id)
        return await _continue_in_fresh_workspace(pool, thread_id, workspace)


async def _continue_in_fresh_workspace(pool: ConnectionPool, thread_id: str, landed: ThreadWorkspace) -> ThreadWorkspace:
    summary = await engine.get_thread(thread_id)
    if summary.status not in engine.TURN_STARTING_STATUSES:
        raise WorkspaceEnded(f"{_end_reason(landed)} Send again once the running turn has ended.")
    await engine.require_move(thread_id)  # an outdated engine is asked again and again: no worktree per attempt
    owner = await asyncio.to_thread(thread_owners.owner_of, pool, thread_id)
    opened = await open_workspace(Path(landed.repo), landed.title, str(owner))
    if opened is None:
        raise WorkspaceEnded(f"{_end_reason(landed)} `{landed.repo}` is no longer registered with the factory.")
    try:
        await engine.move_thread(thread_id, opened.folder)
        contexts = str(_context_file_of(landed.id).parent)
        await asyncio.to_thread(ThreadConfigs(pool).replace_context_file, thread_id, contexts, str(opened.context_file))
        await asyncio.to_thread(_rebind, pool, thread_id, landed.id, opened.workspace)
    except BaseException:
        await release_unbound(opened.workspace.id)
        raise
    await tell(pool, thread_id, f"This session continues on branch `{opened.workspace.branch}`, fresh from `{landed.target}`.")
    return opened.workspace


async def conflict_to_tell(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> WorkspaceConflict | None:
    """Sync the workspace with its target; the conflict the thread's agent was not told yet, now marked told.

    A workspace the factory cannot sync now (landing, ended) is left as it is.
    """
    if workspace.state not in SYNCABLE_STATES:
        return None
    sync = await factory_cli.factory_call("workspaces.sync", {"id": workspace.id})
    conflict = _sorted_conflict(sync.get("conflict"))
    is_new = await asyncio.to_thread(_mark_told, pool, thread_id, conflict)
    return conflict if is_new else None


async def untell_conflict(pool: ConnectionPool, thread_id: str, conflict: WorkspaceConflict) -> None:
    """Forget that *conflict* was told: the send carrying it did not reach the agent."""
    await asyncio.to_thread(_unmark_told, pool, thread_id, conflict)


async def is_continuation_untold(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> bool:
    """Whether the thread's agent was not told yet that it works in *workspace* now, its old worktree gone."""
    return await asyncio.to_thread(_is_continuation_untold, pool, thread_id, workspace.id)


async def mark_continuation_told(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> None:
    """Record that a message with `continuation_message` of *workspace* reached the thread's agent."""
    await asyncio.to_thread(_mark_continuation_told, pool, thread_id, workspace.id)


def continuation_message(workspace: ThreadWorkspace) -> str:
    """The note that tells the agent it works in a fresh worktree now, put before the user's message."""
    return (
        f"The earlier work of this session landed on `{workspace.target}` and its worktree is gone. "
        f"You now work in `{workspace.path}` on branch `{workspace.branch}`, forked from the current `{workspace.target}`. "
        "Never read or write under the old worktree's path: another session may use it. Read files again before you edit them."
    )


def conflict_message(conflict: WorkspaceConflict) -> str:
    """The note that tells the agent to resolve the conflict, put before the user's message."""
    files = ", ".join(f"`{file}`" for file in conflict.files)
    return (
        f"Merging `{conflict.target}` into this worktree left conflicts in {files}. "
        "Resolve the conflict markers in these files and commit the merge before you continue."
    )


async def request_review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace:
    """Have the agent asked for its brief, after which the review starts by itself; `FollowUpPending` while one is.

    Only an open workspace can be reviewed: for any other the factory is asked at once, so its refusal reaches the user.
    """
    binding = await _require_binding(pool, thread_id)
    await _refuse_while_following_up(pool, binding)
    workspace = await workspace_of(pool, thread_id)
    if workspace is None:
        raise NoThreadWorkspace(thread_id)
    if workspace.state != "open":
        return await review(pool, thread_id, brief=None)
    follow_up = PendingFollowUp(kind="brief", attempt=None, step="requested", requested_at=datetime.now(UTC))
    await asyncio.to_thread(_insert_follow_up, pool, thread_id, follow_up)
    return await _reconciled(pool, thread_id, workspace)


async def review(pool: ConnectionPool, thread_id: str, brief: str | None) -> ThreadWorkspace:
    """Start the review of the thread's workspace with the agent's *brief*; the workspace in state `reviewing`."""
    binding = await _require_binding(pool, thread_id)
    params = {"id": binding.workspace_id}
    if brief is not None:
        params["brief"] = brief
    view = await factory_cli.factory_call("workspaces.review", params)
    return await _reconciled(pool, thread_id, _thread_workspace(view))


async def land(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace:
    """Land the thread's workspace for a Merge click and have the landing watched; `FollowUpPending` while one is.

    The answer is the workspace in state `landing`.
    """
    await _require_binding(pool, thread_id)
    follow_up = PendingFollowUp(kind="fix", attempt=None, step="starting", requested_at=datetime.now(UTC))
    async with follow_up_lock(pool, thread_id) as is_locked:
        if not is_locked:
            raise FollowUpPending
        await asyncio.to_thread(_insert_follow_up, pool, thread_id, follow_up)
        try:
            return await start_landing(pool, thread_id)
        except Exception:
            await end_follow_up(pool, thread_id)
            raise


async def start_landing(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace:
    """Start the landing of a follow-up claimed in step `starting`, which then waits for its end."""
    binding = await _require_binding(pool, thread_id)
    view = await factory_cli.factory_call("workspaces.land", {"id": binding.workspace_id})
    await move_follow_up(pool, thread_id, "starting", "landing")
    return await _reconciled(pool, thread_id, _thread_workspace(view))


async def rename(pool: ConnectionPool, thread_id: str, branch: str) -> ThreadWorkspace:
    """Rename the branch of the thread's workspace; every thread bound to it and its context file name the new one."""
    binding = await _require_binding(pool, thread_id)
    view = await factory_cli.factory_call("workspaces.rename", {"id": binding.workspace_id, "branch": branch})
    workspace = _thread_workspace(view)
    await asyncio.to_thread(_store_branch, pool, workspace.id, workspace.branch)
    if not workspace.is_ended:
        preview = await asyncio.to_thread(workspace_preview.status, workspace.id)
        await asyncio.to_thread(_write_context_file, workspace, preview)
    return await _reconciled(pool, thread_id, workspace)


async def release_opened(pool: ConnectionPool, thread_id: str) -> None:
    """Release the workspace the thread was opened for, forget its preview and drop its context file.

    Nothing for any other thread.
    """
    binding = await asyncio.to_thread(_binding_of, pool, thread_id)
    if binding is None or not binding.is_opener:
        return
    try:
        view = await factory_cli.factory_call("workspaces.release", {"id": binding.workspace_id})
    except factory_cli.FactoryCallError as exc:
        if exc.code != UNKNOWN_WORKSPACE:
            raise
        released = binding.as_released()
    else:
        released = _thread_workspace(view)
    await _reconciled(pool, thread_id, released)
    _context_file_of(binding.workspace_id).unlink(missing_ok=True)


async def tell(pool: ConnectionPool, thread_id: str, text: str) -> None:
    """Show *text* to the user as a workspace notice in the thread's transcript."""
    notice = UiPart(call_id=str(uuid4()), tool=NOTICE_TOOL, tool_call_id=None, at=datetime.now(UTC), content=text)
    await asyncio.to_thread(ThreadUiParts(pool).add, thread_id, notice)


def pending_follow_ups(pool: ConnectionPool) -> dict[str, PendingFollowUp]:
    """Every pending follow-up by the thread that clicked."""
    with pool.connection() as connection:
        rows = connection.execute("SELECT thread_id, follow_up FROM thread_workspaces WHERE follow_up IS NOT NULL").fetchall()
    return {thread_id: PendingFollowUp.model_validate(follow_up) for thread_id, follow_up in rows}


def follow_up_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]:
    """Hold the thread's follow-up against every other caller, gone with this process; False when another holds it."""
    return _follow_up_locks(pool).hold(thread_id)


class _FollowUpLocks:
    """The follow-up locks this process holds: Postgres session locks on one pooled connection, returned once none is held.

    - A session may take a lock it already has again, so `_holders` keeps the callers within this process apart
    - One thread runs every acquire and release in order: a release also undoes an acquire whose caller was cancelled
    - A broken connection frees every lock: its replacement takes those of the `_holders` again
    """

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool
        self._connection: Connection | None = None
        self._holders: dict[str, object] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="follow-up-locks")

    @asynccontextmanager
    async def hold(self, thread_id: str) -> AsyncIterator[bool]:
        holder = object()
        try:
            yield await asyncio.wrap_future(self._executor.submit(self._acquire, thread_id, holder))
        finally:
            await asyncio.shield(asyncio.wrap_future(self._executor.submit(self._release, thread_id, holder)))

    def _acquire(self, thread_id: str, holder: object) -> bool:
        if thread_id in self._holders:
            return False
        try:
            is_locked = self._call_lock_function("pg_try_advisory_lock", thread_id)
            if is_locked:
                self._holders[thread_id] = holder
            return is_locked
        finally:
            self._return_unused_connection()

    def _release(self, thread_id: str, holder: object) -> None:
        if self._holders.get(thread_id) is not holder:
            return
        del self._holders[thread_id]
        try:
            self._call_lock_function("pg_advisory_unlock", thread_id)
        except OperationalError:
            log.warning("The connection of the follow-up locks broke, which freed them", exc_info=True)
        finally:
            self._return_unused_connection()

    def _call_lock_function(self, name: Literal["pg_try_advisory_lock", "pg_advisory_unlock"], thread_id: str) -> bool:
        connection = self._usable_connection()
        # Committed at once: the locks outlive the transaction, and the connection does not idle in one.
        with connection.transaction():
            query = f"SELECT {name}(hashtext(%s))"
            (is_done,) = connection.execute(query, (f"{_LOCK_PREFIX}{thread_id}",)).fetchone()
        return is_done

    def _usable_connection(self) -> Connection:
        if self._connection is not None and self._connection.closed:
            self._return_connection(self._connection)
        if self._connection is None:
            self._connection = self._pool.getconn()
            for thread_id in self._holders:
                self._call_lock_function("pg_try_advisory_lock", thread_id)
        return self._connection

    def _return_unused_connection(self) -> None:
        if self._connection is not None and not self._holders:
            self._return_connection(self._connection)

    def _return_connection(self, connection: Connection) -> None:
        self._connection = None
        self._pool.putconn(connection)


@cache
def _follow_up_locks(pool: ConnectionPool) -> _FollowUpLocks:
    return _FollowUpLocks(pool)


async def move_follow_up(
    pool: ConnectionPool,
    thread_id: str,
    from_step: FollowUpStep,
    to_step: FollowUpStep,
    *,
    turn: str | None = None,
    attempt: int | None = None,
) -> bool:
    """Move the thread's follow-up on; only the one caller that gets True goes on.

    *turn* (the one it now waits for) and *attempt* stay as stored when None.
    """
    changes: dict[str, str | int] = {"step": to_step}
    if turn is not None:
        changes["turn"] = turn
    if attempt is not None:
        changes["attempt"] = attempt
    return await asyncio.to_thread(_update_follow_up, pool, thread_id, from_step, changes)


async def end_follow_up(pool: ConnectionPool, thread_id: str) -> None:
    """Nothing is pending on the thread's workspace any more."""
    await asyncio.to_thread(_delete_follow_up, pool, thread_id)


async def _refuse_while_following_up(pool: ConnectionPool, binding: _Binding) -> None:
    if await asyncio.to_thread(_follow_up_of, pool, binding.workspace_id) is not None:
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
        follow_up = await asyncio.to_thread(_follow_up_of, pool, workspace.id)
        return workspace.model_copy(update={"follow_up": _shown_follow_up(workspace, follow_up)})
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


def _shown_follow_up(workspace: ThreadWorkspace, stored: PendingFollowUp | None) -> FollowUp | None:
    """What the UI shows of the *stored* follow-up of a workspace that neither lands nor is reviewed."""
    if stored is None:
        return None
    if stored.kind == "brief":
        return FollowUp(kind="brief", attempt=None)
    attempt = stored.attempt
    if stored.step == "landing":  # the landing ended, its outcome is not acted on yet
        has_fixable_failure = workspace.last_land is not None and workspace.last_land.is_fixable
        attempt = stored.next_attempt if has_fixable_failure else None
    return None if attempt is None else FollowUp(kind="fix", attempt=attempt)


def _end_reason(workspace: ThreadWorkspace) -> str:
    if workspace.state == "landed":
        commit = workspace.last_land.commit if workspace.last_land is not None else None
        landed_as = f" as commit {commit}" if commit else ""
        return f"The work of this session landed on `{workspace.target}`{landed_as}; its workspace has ended."
    return f"This session's workspace was released; its work stays on branch `{workspace.branch}`."


def _way_on(workspace: ThreadWorkspace) -> str:
    if workspace.state == "landed":
        return f"Your next message continues on a fresh branch from `{workspace.target}`."
    return "Start a new session to continue."


def _thread_workspace(view: dict[str, Any]) -> ThreadWorkspace:
    """The factory's `WorkspaceView` (camelCase, contract factory-workspaces) as the backend's model, without follow-up."""
    try:
        last_land = view["lastLand"]
        review_view = view["review"]
        full_run = view.get("fullRun")
        return ThreadWorkspace(
            id=view["id"],
            title=view["title"],
            repo=view["repo"],
            branch=view["branch"],
            target=view["target"],
            path=view["path"],
            state=view["state"],
            behind=view["behind"],
            conflict=view["conflict"],
            last_land=None if last_land is None else WorkspaceLanding(
                ok=last_land["ok"],
                commit=last_land.get("commit"),
                reason=last_land.get("reason"),
                detail=last_land.get("detail"),
            ),
            review=None if review_view is None else WorkspaceReview(
                state=review_view["state"],
                verdict=review_view.get("verdict"),
                findings=review_view.get("findings", []),
                has_brief=review_view.get("brief") is not None,
            ),
            follow_up=None,
            full_run=None if full_run is None else WorkspaceFullRun(
                state=full_run["state"],
                failing=full_run["failing"],
                fix_task=full_run["fixTask"],
            ),
        )
    except (KeyError, TypeError, ValidationError) as exc:
        raise UpstreamContractError(f"The factory answered a workspace of an unknown shape: {exc}") from exc


def _sorted_conflict(conflict: dict[str, Any] | None) -> WorkspaceConflict | None:
    """The sync's conflict with its files sorted, so the same conflict compares equal however the factory lists it."""
    if conflict is None:
        return None
    parsed = WorkspaceConflict.model_validate(conflict)
    return parsed.model_copy(update={"files": sorted(parsed.files)})


def _context_file_of(workspace_id: str) -> Path:
    return (state_dir() / "thread-workspaces" / f"{workspace_id}.md").absolute()


def _write_context_file(workspace: ThreadWorkspace, preview: WorkspacePreview | None) -> Path:
    """Write the context file of the workspace's threads; its absolute path."""
    text = (
        f"This session works in its own git worktree on branch `{workspace.branch}`, "
        f"which lands on `{workspace.target}`; commit your work to that branch."
    )
    if preview is not None:
        text += f" The worktree's running app answers at {preview.agent_url}."
    text += (
        "\nStore a commit message the user agrees on in the chat with"
        f" `factory workspaces.commitMessage '{{\"id\": \"{workspace.id}\", \"message\": \"<title>\\n\\n<body>\"}}'`"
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


def _rebind(pool: ConnectionPool, thread_id: str, landed_id: str, workspace: ThreadWorkspace) -> None:
    """Make the thread the opener of *workspace*, with nothing told or pending, in place of the landed one.

    `WorkspaceEnded` when its row is gone: nothing would ever release a workspace no thread is bound to.
    """
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET workspace_id = %s, is_opener = true, ended_state = NULL, told_conflict = NULL,"
            " follow_up = NULL, continuation_untold = true, title = %s, repo = %s, branch = %s, target = %s"
            " WHERE thread_id = %s AND workspace_id = %s",
            (workspace.id, workspace.title, workspace.repo, workspace.branch, workspace.target, thread_id, landed_id),
        )
    if cursor.rowcount != 1:
        raise WorkspaceEnded("This session was removed while its fresh workspace was being opened.")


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


def _insert_follow_up(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """Store the workspace's one follow-up; `FollowUpPending` when any of its threads already has one."""
    try:
        with pool.connection() as connection:
            cursor = connection.execute(
                "UPDATE thread_workspaces SET follow_up = %s WHERE thread_id = %s AND follow_up IS NULL",
                (Jsonb(follow_up.model_dump(mode="json")), thread_id),
            )
    except UniqueViolation as exc:
        raise FollowUpPending from exc
    if cursor.rowcount != 1:
        raise FollowUpPending


def _follow_up_of(pool: ConnectionPool, workspace_id: str) -> PendingFollowUp | None:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT follow_up FROM thread_workspaces WHERE workspace_id = %s AND follow_up IS NOT NULL", (workspace_id,)
        ).fetchone()
    return None if row is None else PendingFollowUp.model_validate(row[0])


def _update_follow_up(
    pool: ConnectionPool, thread_id: str, from_step: FollowUpStep, changes: dict[str, str | int]
) -> bool:
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s WHERE thread_id = %s AND follow_up->>'step' = %s",
            (Jsonb(changes), thread_id, from_step),
        )
    return cursor.rowcount == 1


def _delete_follow_up(pool: ConnectionPool, thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET follow_up = NULL WHERE thread_id = %s", (thread_id,))


def _claim_end(pool: ConnectionPool, thread_id: str, ended: ThreadWorkspace) -> bool:
    """Record that the thread learns its workspace ended, which has no follow-up then; whether this call was the first to.

    Not for a thread that was moved to another workspace since *ended* was read.
    """
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET ended_state = %s"
            " WHERE thread_id = %s AND workspace_id = %s AND ended_state IS NULL",
            (ended.state, thread_id, ended.id),
        )
        connection.execute(
            "UPDATE thread_workspaces SET follow_up = NULL WHERE workspace_id = %s AND follow_up IS NOT NULL", (ended.id,)
        )
    return cursor.rowcount == 1


def _unclaim_end(pool: ConnectionPool, thread_id: str, workspace_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET ended_state = NULL WHERE thread_id = %s AND workspace_id = %s",
            (thread_id, workspace_id),
        )


def _mark_told(pool: ConnectionPool, thread_id: str, conflict: WorkspaceConflict | None) -> bool:
    """Record *conflict* as the one told (None: no conflict left); whether it is one the thread was not told yet."""
    told = None if conflict is None else Jsonb(conflict.model_dump())
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET told_conflict = %s"
            " WHERE thread_id = %s AND told_conflict IS DISTINCT FROM %s::jsonb",
            (told, thread_id, told),
        )
    return conflict is not None and cursor.rowcount == 1


def _unmark_told(pool: ConnectionPool, thread_id: str, conflict: WorkspaceConflict) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET told_conflict = NULL WHERE thread_id = %s AND told_conflict = %s",
            (thread_id, Jsonb(conflict.model_dump())),
        )
