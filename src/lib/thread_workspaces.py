"""Which factory workspace an agent thread works in (contract thread-workspaces), and its life from start to end.

- A thread's workspace is the factory's `WorkspaceView` (contract factory-workspaces) in the backend's snake_case,
  reduced to what the UI shows; the factory is reached only through `lib.factory_cli.factory_call`, the preview only
  through `lib.workspace_preview`
- The only writer of `thread_workspaces`: one row per bound thread. Forks and side questions get a row naming the
  same workspace; only the opener's row (`is_opener`) releases it
- Once-only across the production workers, both settled by one conditional UPDATE whose row count picks one winner:
  - the end notice: setting `ended_state` from NULL wins the thread's transcript notice and the preview's `forget`;
    a failure in either resets the claim, so a later read retries
  - the conflict message: replacing `told_conflict` by a different conflict wins telling it; a sync without conflict
    clears it, so a resolved conflict that recurs is told again; a send the engine refuses untells it
- The context file (deviation `contextFiles`) lives under `$XDG_STATE_HOME/gigachad-bot/thread-workspaces/`, outside
  the worktree, one per workspace; forks share it through their copied config record. It is removed only once the
  workspace ended (or never got a thread): the engine reads it at every turn of an open workspace's threads
- A bound workspace the factory no longer knows (`workspaces.get` answers `not_found`) counts as released, described
  by what the row kept from its opening
- A factory refusal escapes as `lib.factory_cli.FactoryCallError`, except `not_found` on open (no registered
  repository), which answers None; callers check thread ownership themselves
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ValidationError

from config import state_dir
from lib import factory_cli, workspace_preview
from lib.thread_ui_parts import ThreadUiParts, UiPart
from lib.upstream import UpstreamContractError

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from lib.thread_configs import Deviations
    from lib.workspace_preview import WorkspacePreview

log = logging.getLogger(__name__)

WorkspaceState = Literal["open", "conflict", "landing", "reviewing", "landed", "released"]
ENDED_STATES: frozenset[WorkspaceState] = frozenset({"landed", "released"})
# The factory refuses a sync while landing and after the end.
SYNCABLE_STATES: frozenset[WorkspaceState] = frozenset({"open", "conflict", "reviewing"})
UNREGISTERED_REPOSITORY = "not_found"
UNKNOWN_WORKSPACE = "not_found"
NOTICE_TOOL = "workspace"


class NoThreadWorkspace(Exception):
    """The thread works in no workspace."""


class WorkspaceEnded(Exception):
    """The thread's workspace landed or was released: no turn or `!` command starts in it; the message says why."""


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


class WorkspaceReview(BaseModel):
    """The workspace's review: running, or done with its verdict and findings."""

    state: Literal["running", "done"]
    verdict: Literal["approve", "changes"] | None
    findings: list[str]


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
    raise WorkspaceEnded(f"{_end_reason(workspace)} Start a new session to continue.")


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


def conflict_message(conflict: WorkspaceConflict) -> str:
    """The note that tells the agent to resolve the conflict, put before the user's message."""
    files = ", ".join(f"`{file}`" for file in conflict.files)
    return (
        f"Merging `{conflict.target}` into this worktree left conflicts in {files}. "
        "Resolve the conflict markers in these files and commit the merge before you continue."
    )


async def review(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace:
    """Start the review of the thread's workspace; the workspace in state `reviewing`."""
    binding = await _require_binding(pool, thread_id)
    view = await factory_cli.factory_call("workspaces.review", {"id": binding.workspace_id})
    return await _reconciled(pool, thread_id, _thread_workspace(view))


async def land(pool: ConnectionPool, thread_id: str) -> ThreadWorkspace:
    """Land the thread's workspace on its target; the workspace in state `landing`."""
    binding = await _require_binding(pool, thread_id)
    view = await factory_cli.factory_call("workspaces.land", {"id": binding.workspace_id})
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


async def _require_binding(pool: ConnectionPool, thread_id: str) -> _Binding:
    binding = await asyncio.to_thread(_binding_of, pool, thread_id)
    if binding is None:
        raise NoThreadWorkspace(thread_id)
    return binding


async def _reconciled(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> ThreadWorkspace:
    """*workspace*, after the one reader that first sees it ended told the thread and forgot its preview and context."""
    if not workspace.is_ended:
        return workspace
    is_first_to_see_end = await asyncio.to_thread(_claim_end, pool, thread_id, workspace.state)
    if not is_first_to_see_end:
        return workspace
    try:
        await asyncio.to_thread(workspace_preview.forget, workspace.id)
        _context_file_of(workspace.id).unlink(missing_ok=True)
        await asyncio.to_thread(ThreadUiParts(pool).add, thread_id, _end_notice(workspace))
    except BaseException:
        await asyncio.to_thread(_unclaim_end, pool, thread_id)
        raise
    return workspace


def _end_reason(workspace: ThreadWorkspace) -> str:
    if workspace.state == "landed":
        commit = workspace.last_land.commit if workspace.last_land is not None else None
        landed_as = f" as commit {commit}" if commit else ""
        return f"The work of this session landed on `{workspace.target}`{landed_as}; its workspace has ended."
    return f"This session's workspace was released; its work stays on branch `{workspace.branch}`."


def _end_notice(workspace: ThreadWorkspace) -> UiPart:
    text = f"{_end_reason(workspace)} No further turns run in it."
    return UiPart(call_id=str(uuid4()), tool=NOTICE_TOOL, tool_call_id=None, at=datetime.now(UTC), content=text)


def _thread_workspace(view: dict[str, Any]) -> ThreadWorkspace:
    """The factory's `WorkspaceView` (camelCase, contract factory-workspaces) as the backend's model."""
    try:
        last_land = view["lastLand"]
        review_view = view["review"]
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
    """Write the one context line of the workspace's threads; its absolute path."""
    line = (
        f"This session works in its own git worktree on branch `{workspace.branch}`, "
        f"which lands on `{workspace.target}`; commit your work to that branch."
    )
    if preview is not None:
        line += f" The worktree's running app answers at {preview.agent_url}."
    context_file = _context_file_of(workspace.id)
    context_file.parent.mkdir(parents=True, exist_ok=True)
    context_file.write_text(line + "\n", encoding="utf-8")
    return context_file


def _insert_binding(pool: ConnectionPool, thread_id: str, workspace: ThreadWorkspace) -> None:
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO thread_workspaces (thread_id, workspace_id, is_opener, title, repo, branch, target)"
            " VALUES (%s, %s, true, %s, %s, %s, %s)",
            (thread_id, workspace.id, workspace.title, workspace.repo, workspace.branch, workspace.target),
        )


def _copy_binding(pool: ConnectionPool, thread_id: str, parent_thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO thread_workspaces (thread_id, workspace_id, is_opener, ended_state, title, repo, branch, target)"
            " SELECT %s, workspace_id, false, ended_state, title, repo, branch, target"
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


def _claim_end(pool: ConnectionPool, thread_id: str, ended_state: WorkspaceState) -> bool:
    """Record that the thread learns its workspace ended; whether this call was the first to."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET ended_state = %s WHERE thread_id = %s AND ended_state IS NULL",
            (ended_state, thread_id),
        )
    return cursor.rowcount == 1


def _unclaim_end(pool: ConnectionPool, thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET ended_state = NULL WHERE thread_id = %s", (thread_id,))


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
