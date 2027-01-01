"""`/api/threads/{thread_id}/workspace`: the factory workspace of the user's own agent thread, its review and merge, its live
preview and its diff.

Nothing here is pushed: the browser polls `POST /api/threads/workspaces`, which answers the states of many threads that differ
from what it holds. In a preview of the app, a thread the preview did not create cannot be changed.
"""

import asyncio
from collections.abc import Callable
from functools import partial
import hashlib
import logging
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

from backend.http_plumbing import http_errors
from backend.identity import host_access_only
from backend.routes.deps import ThreadOpenToPreviews, get_pool, get_thread_owners, owned_thread
from backend.routes.factory import factory_result
from backend.routes.upstream import UPSTREAM_ERRORS
from lib.factory_client.factory_cli import FactoryCallError, FactoryCliMissing
from lib.factory_client.factory_task_code import DiffStart, FactoryTaskRef, TaskCodeUnavailable, TaskDiff, task_diff
from lib.foundation.git import GitError
from lib.previews import workspace_preview
from lib.previews.preview_runtime import PreviewError
from lib.previews.workspace_preview import WorkspacePreview
from lib.threads import spare_threads, thread_workspaces
from lib.threads.own_threads import is_foreign_thread
from lib.threads.thread_owners import ThreadNotOwned, ThreadOwners
from lib.threads.thread_workspaces import NoThreadWorkspace, SessionBusy, ThreadWorkspace, WorkspaceBusy, WorkspaceEnded
from lib.threads.workspace_follow_up_store import FollowUpPending

logger = logging.getLogger(__name__)

NO_WORKSPACE = "The thread works in no workspace"
MAX_CONCURRENT_READS = 6
# Below the page's fastest pace of 2 s, so that a slow thread does not slow the others down
READ_TOGETHER_SECONDS = 1.5
# What a thread's read can raise without a fault in this app
KNOWN_READ_FAILURES = (ThreadNotOwned, FactoryCallError, FactoryCliMissing, *UPSTREAM_ERRORS)

OwnedThread = Annotated[str, Depends(owned_thread)]
Owners = Annotated[ThreadOwners, Depends(get_thread_owners)]
Pool = Annotated[ConnectionPool, Depends(get_pool)]

router = APIRouter(prefix="/api/threads", tags=["threads"], dependencies=[host_access_only("agent threads")])


class RenameWorkspace(BaseModel):
    branch: str


class ThreadWorkspaceState(BaseModel):
    """A thread's workspace, None without one, and its preview, None when the workspace landed or offers none."""

    workspace: ThreadWorkspace | None
    preview: WorkspacePreview | None


class HeldWorkspaces(BaseModel):
    """The version of the state the caller holds of each thread it asks about, None where it knows none."""

    versions: dict[str, str | None]


class VersionedWorkspaceState(BaseModel):
    """A state and the version that stands for its whole content."""

    version: str
    state: ThreadWorkspaceState


class WorkspaceChanges(BaseModel):
    """What differs from the held states; a thread named nowhere is unchanged.

    - `failed`: why a thread could not be read
    - `late`: threads whose read took too long to wait for, to be read one by one
    """

    changed: dict[str, VersionedWorkspaceState]
    failed: dict[str, str]
    late: list[str]


async def _state_of(pool: ConnectionPool, workspace: ThreadWorkspace | None) -> ThreadWorkspaceState:
    if workspace is None:
        return ThreadWorkspaceState(workspace=None, preview=None)
    return ThreadWorkspaceState(workspace=await thread_workspaces.as_shown(pool, workspace), preview=await _preview_of(workspace))


async def _preview_of(workspace: ThreadWorkspace) -> WorkspacePreview | None:
    if workspace.state == "released":
        return await asyncio.to_thread(workspace_preview.offered, Path(workspace.repo))
    return None if workspace.is_ended else await asyncio.to_thread(workspace_preview.status, workspace.id)


async def _read_owned(pool: ConnectionPool, owners: ThreadOwners, thread_id: str) -> VersionedWorkspaceState:
    await asyncio.to_thread(owners.require, thread_id)
    state = await _state_of(pool, await thread_workspaces.reconciled_workspace_of(pool, thread_id))
    version = hashlib.blake2b(state.model_dump_json().encode(), digest_size=16).hexdigest()
    return VersionedWorkspaceState(version=version, state=state)


def _failure_text(thread_id: str, failure: BaseException) -> str:
    if not isinstance(failure, KNOWN_READ_FAILURES):
        logger.error("Reading the workspace of thread %s failed", thread_id, exc_info=failure)
    return "Thread not found" if isinstance(failure, ThreadNotOwned) else str(failure)


# The event loop keeps only weak references to tasks, and a late read goes on after its request was answered
_running_reads: set[asyncio.Task[VersionedWorkspaceState]] = set()


@router.post("/workspaces")
async def post_read_workspaces(body: HeldWorkspaces, pool: Pool, owners: Owners) -> WorkspaceChanges:
    """Read the workspaces of many threads and answer the states that differ from the held ones; changes nothing itself."""
    slots = asyncio.Semaphore(MAX_CONCURRENT_READS)

    async def read_in_slot(thread_id: str) -> VersionedWorkspaceState:
        async with slots:
            return await _read_owned(pool, owners, thread_id)

    reads = {thread_id: asyncio.create_task(read_in_slot(thread_id)) for thread_id in body.versions}
    for read in reads.values():
        _running_reads.add(read)
        read.add_done_callback(_running_reads.discard)
    if reads:
        await asyncio.wait(reads.values(), timeout=READ_TOGETHER_SECONDS)

    changes = WorkspaceChanges(changed={}, failed={}, late=[])
    for thread_id, read in reads.items():
        if not read.done():
            changes.late.append(thread_id)
        elif (failure := read.exception()) is not None:
            changes.failed[thread_id] = _failure_text(thread_id, failure)
        elif read.result().version != body.versions[thread_id]:
            changes.changed[thread_id] = read.result()
    return changes


@router.get("/{thread_id}/workspace")
async def get_workspace(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState:
    return await _state_of(pool, await factory_result(thread_workspaces.reconciled_workspace_of(pool, thread_id)))


@router.post("/{thread_id}/workspace/review")
async def post_review(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState:
    with http_errors((NoThreadWorkspace, 409, NO_WORKSPACE), ((FollowUpPending, WorkspaceBusy, WorkspaceEnded), 409, None)):
        workspace = await factory_result(thread_workspaces.request_review(pool, thread_id))
    return await _state_of(pool, workspace)


@router.post("/{thread_id}/workspace/land")
async def post_land(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState:
    with http_errors((NoThreadWorkspace, 409, NO_WORKSPACE), ((FollowUpPending, WorkspaceBusy, WorkspaceEnded), 409, None)):
        workspace = await factory_result(thread_workspaces.land(pool, thread_id))
    return await _state_of(pool, workspace)


@router.post("/{thread_id}/workspace/retry")
async def post_retry(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState:
    """Merge as `land` does, but with the gates: for a merge that failed."""
    with http_errors((NoThreadWorkspace, 409, NO_WORKSPACE), ((FollowUpPending, WorkspaceBusy, WorkspaceEnded), 409, None)):
        workspace = await factory_result(thread_workspaces.land(pool, thread_id, skips_gates=False))
    return await _state_of(pool, workspace)


@router.post("/{thread_id}/workspace/rename")
async def post_rename(thread_id: OwnedThread, pool: Pool, body: RenameWorkspace) -> ThreadWorkspaceState:
    with http_errors((NoThreadWorkspace, 409, NO_WORKSPACE)):
        workspace = await factory_result(thread_workspaces.rename(pool, thread_id, body.branch.strip()))
    return await _state_of(pool, workspace)


@router.post("/{thread_id}/workspace/preview/select")
async def post_select_preview(
    thread_id: ThreadOpenToPreviews, pool: Pool, fresh_data: bool = False,
) -> ThreadWorkspaceState:
    """Start the preview, on a new copy of the development data with `fresh_data`.

    A session whose workspace was released first gets a worktree on its branch again.
    """
    workspace = await factory_result(thread_workspaces.reconciled_workspace_of(pool, thread_id))
    is_foreign = await asyncio.to_thread(is_foreign_thread, thread_id)
    if workspace is not None and workspace.state == "released" and not is_foreign:
        with http_errors((WorkspaceEnded, 409, None)):
            return await factory_result(_select_in_fresh_worktree(pool, thread_id, fresh_data))
    return await _after_preview_change(pool, thread_id, partial(_select, fresh_data=fresh_data))


def _select(workspace: ThreadWorkspace, fresh_data: bool) -> WorkspacePreview | None:
    if workspace.path is None:
        return None
    return workspace_preview.select(workspace.id, Path(workspace.repo), Path(workspace.path), fresh_data=fresh_data)


async def _select_in_fresh_worktree(pool: ConnectionPool, thread_id: str, fresh_data: bool) -> ThreadWorkspaceState:
    # Within the turn's place: its folder lock keeps the worktree from being parked before the preview runs in it
    async with spare_threads.place_for_turn(pool, thread_id, "work") as place:
        if place is None or place.workspace.is_ended:
            raise SessionBusy("The session has no worktree while its turn runs. Open the preview once that has ended.")
        return await _after_preview_change(pool, thread_id, partial(_select, fresh_data=fresh_data))


@router.post("/{thread_id}/workspace/preview/keep")
async def post_keep_preview(thread_id: ThreadOpenToPreviews, pool: Pool) -> ThreadWorkspaceState:
    return await _after_preview_change(pool, thread_id, lambda workspace: workspace_preview.keep(workspace.id))


@router.post("/{thread_id}/workspace/preview/stop")
async def post_stop_preview(thread_id: ThreadOpenToPreviews, pool: Pool) -> ThreadWorkspaceState:
    return await _after_preview_change(pool, thread_id, lambda workspace: workspace_preview.stop(workspace.id))


async def _after_preview_change(
    pool: ConnectionPool, thread_id: str, change: Callable[[ThreadWorkspace], WorkspacePreview | None],
) -> ThreadWorkspaceState:
    """The thread's state after *change* of its preview; nothing changes without an open workspace or for a foreign thread."""
    workspace = await factory_result(thread_workspaces.reconciled_workspace_of(pool, thread_id))
    if workspace is None or workspace.is_ended or workspace.path is None:
        return await _state_of(pool, workspace)
    if await asyncio.to_thread(is_foreign_thread, thread_id):
        return await _state_of(pool, workspace)
    with http_errors((PreviewError, 503, None)):
        preview = await asyncio.to_thread(change, workspace)
    return ThreadWorkspaceState(workspace=await thread_workspaces.as_shown(pool, workspace), preview=preview)


@router.get("/{thread_id}/workspace/diff")
async def get_workspace_diff(thread_id: OwnedThread, pool: Pool, since: DiffStart = "target") -> TaskDiff:
    """The workspace's code, uncommitted work included, against its target or the commit it started on."""
    workspace = await factory_result(thread_workspaces.reconciled_workspace_of(pool, thread_id))
    if workspace is None:
        raise HTTPException(409, NO_WORKSPACE)
    if since == "session" and workspace.start_commit is None:
        raise HTTPException(409, "The commit this workspace started on was not recorded")
    base = workspace.start_commit if since == "session" else None
    code = FactoryTaskRef(
        id=workspace.id, repo=workspace.repo, branch=workspace.branch, target=workspace.target, merged=None,
    )
    with http_errors((TaskCodeUnavailable, 409, None), (GitError, 500, None)):
        return await asyncio.to_thread(task_diff, code, base)
