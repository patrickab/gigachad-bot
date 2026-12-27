"""`/api/threads/{thread_id}/workspace`: a thread's factory workspace and its live preview (contract thread-workspaces).

- Every route needs host access and the thread's ownership (`owned_thread`: another user's or unknown answers 404)
- In a preview (contract own-threads) a thread it did not create answers 409 on `review`, `land`, `retry` and `rename`; the
  `preview/...` routes answer its state like `GET` and change nothing
- Answers the workspace (`lib.threads.thread_workspaces`) with its preview (`lib.previews.workspace_preview`); an ended workspace
  (landed, released) has no preview
- Of these routes only `POST .../preview/select` (the user opens it) starts the open workspace's preview, `preview/keep`
  counts a running one as used (its panel is in view), `preview/stop` ends it (the user closes it) unless an agent's
  browser has it open: then it runs on and is answered as such. `select` answers 503 with the reason when the preview
  cannot be set up (no free ports or database, invalid `preview` section)
- `review`, `land`, `retry` and `rename` (the branch, so it says what the work is about) of a thread without a workspace
  answer 409; a factory refusal on any route answers as `routes.factory.factory_result` maps it, `{"detail": {code, message, detail?}}`
- `review` has the thread's agent start review, fixes and merge with its own brief (its tool `review_fix_merge`,
  `routes.tool_server`), 409 unless the workspace is open or while a reading turn runs; an idle
  reading session is moved back into its worktree first; `review`, `land` and
  `retry` answer 409 while a follow-up is pending on the workspace
- `land` merges without review and gates, at once or as soon as no session works in the worktree (contract
  central-worktree-rule), and has the landing watched: one that fails on a conflict goes to the agent (`follow_up` kind
  `fix`) and starts again by itself, so it counts as pending from the click until it is settled
- `retry` tries a failed merge again: like `land`, but with the gates
- A shown `follow_up` names in `waits_for` the sessions that work in the worktree now; only then the engine is asked for them
- An open workspace says in `has_uncommitted_changes` whether its folder holds uncommitted files; every workspace, also
  an ended one, says in `has_unmerged_work` whether its target lacks any of its work; both read from git each time
- Every read reconciles the stored workspace with the factory's (`thread_workspaces.workspace_of`)
- Outcomes of a review or landing are not pushed: the browser polls `GET`
- `GET .../diff` answers the workspace's code (its worktree, uncommitted changes included) against where its branch left
  the target, as a factory task's diff; 409 without a workspace or once its branch or target is gone
"""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

from backend.http_plumbing import http_errors
from backend.identity import host_access_only
from backend.routes.deps import changes_thread, get_pool, owned_thread
from backend.routes.factory import factory_result
from lib.factory_client.factory_task_code import DiffStart, FactoryTaskRef, TaskCodeUnavailable, TaskDiff, task_diff
from lib.foundation.git import GitError
from lib.previews import workspace_preview
from lib.previews.preview_runtime import PreviewError
from lib.previews.workspace_preview import WorkspacePreview
from lib.threads import thread_workspaces
from lib.threads.own_threads import is_foreign_thread
from lib.threads.thread_workspaces import NoThreadWorkspace, ThreadWorkspace, WorkspaceBusy, WorkspaceEnded
from lib.threads.workspace_follow_up_store import FollowUpPending

NO_WORKSPACE = "The thread works in no workspace"

OwnedThread = Annotated[str, Depends(owned_thread)]
Pool = Annotated[ConnectionPool, Depends(get_pool)]

router = APIRouter(prefix="/api/threads", tags=["threads"], dependencies=[host_access_only("agent threads")])


class RenameWorkspace(BaseModel):
    """The new name of the workspace's branch."""

    branch: str


class ThreadWorkspaceState(BaseModel):
    """A thread's workspace (None: it has none) and its preview (None: no workspace, no preview offered, or ended)."""

    workspace: ThreadWorkspace | None
    preview: WorkspacePreview | None


async def _state_of(pool: ConnectionPool, workspace: ThreadWorkspace | None) -> ThreadWorkspaceState:
    """*workspace* as the UI shows it, with its preview's status."""
    if workspace is None:
        return ThreadWorkspaceState(workspace=None, preview=None)
    preview = None if workspace.is_ended else await asyncio.to_thread(workspace_preview.status, workspace.id)
    return ThreadWorkspaceState(workspace=await thread_workspaces.as_shown(pool, workspace), preview=preview)


@router.get("/{thread_id}/workspace")
async def get_workspace(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState:
    return await _state_of(pool, await factory_result(thread_workspaces.workspace_of(pool, thread_id)))


@router.post("/{thread_id}/workspace/review", dependencies=[changes_thread])
async def post_review(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState:
    with http_errors((NoThreadWorkspace, 409, NO_WORKSPACE), ((FollowUpPending, WorkspaceBusy, WorkspaceEnded), 409, None)):
        workspace = await factory_result(thread_workspaces.request_review(pool, thread_id))
    return await _state_of(pool, workspace)


@router.post("/{thread_id}/workspace/land", dependencies=[changes_thread])
async def post_land(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState:
    with http_errors((NoThreadWorkspace, 409, NO_WORKSPACE), ((FollowUpPending, WorkspaceBusy, WorkspaceEnded), 409, None)):
        workspace = await factory_result(thread_workspaces.land(pool, thread_id))
    return await _state_of(pool, workspace)


@router.post("/{thread_id}/workspace/retry", dependencies=[changes_thread])
async def post_retry(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState:
    """Try a failed merge again, with its gates, once no session works in the worktree."""
    with http_errors((NoThreadWorkspace, 409, NO_WORKSPACE), ((FollowUpPending, WorkspaceBusy, WorkspaceEnded), 409, None)):
        workspace = await factory_result(thread_workspaces.land(pool, thread_id, skips_gates=False))
    return await _state_of(pool, workspace)


@router.post("/{thread_id}/workspace/rename", dependencies=[changes_thread])
async def post_rename(thread_id: OwnedThread, pool: Pool, body: RenameWorkspace) -> ThreadWorkspaceState:
    with http_errors((NoThreadWorkspace, 409, NO_WORKSPACE)):
        workspace = await factory_result(thread_workspaces.rename(pool, thread_id, body.branch.strip()))
    return await _state_of(pool, workspace)


@router.post("/{thread_id}/workspace/preview/select")
async def post_select_preview(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState:
    return await _after_preview_change(
        pool, thread_id, lambda workspace: workspace_preview.select(workspace.id, Path(workspace.repo), Path(workspace.path)),
    )


@router.post("/{thread_id}/workspace/preview/keep")
async def post_keep_preview(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState:
    return await _after_preview_change(pool, thread_id, lambda workspace: workspace_preview.keep(workspace.id))


@router.post("/{thread_id}/workspace/preview/stop")
async def post_stop_preview(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState:
    return await _after_preview_change(pool, thread_id, lambda workspace: workspace_preview.stop(workspace.id))


async def _after_preview_change(
    pool: ConnectionPool, thread_id: str, change: Callable[[ThreadWorkspace], WorkspacePreview | None],
) -> ThreadWorkspaceState:
    """The thread's state after *change* of its workspace's preview; unchanged without an open workspace of its own."""
    workspace = await factory_result(thread_workspaces.workspace_of(pool, thread_id))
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
    workspace = await factory_result(thread_workspaces.workspace_of(pool, thread_id))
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
