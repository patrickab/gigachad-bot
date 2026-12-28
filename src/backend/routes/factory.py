"""`/api/factory/*`: the factory core's actions for logins with host access (`backend.identity.HOST_CAPABILITY`).

- Consumes `lib.factory_client.factory_cli.factory_call`/`factory_read`/`factory_actions`: the backend runs the factory CLI,
  whose core owns repos, settings, `factory.yaml`, tasks and their runners. This backend keeps no factory state
- Provides `POST /api/factory/call {action, params, origin?}` (the core's result as it is; `origin`, the calling Pi
  session, becomes the CLI run's `PI_SESSION_ID`, never a param) and `GET /api/factory/actions` (`{actions}`)
- Provides `GET /api/factory/tasks/{task_id}/diff`: the task's `TaskDiff` computed here from the repo's refs
  (`lib.factory_client.factory_task_code`), uncommitted work included; an unmerged task's base is the core's (`tasks.diff`). Code gone
  or no target yet 409, a git failure 500
- Provides `POST /api/factory/tasks/{task_id}/questions`: a hidden read-only thread in the task's folder for a question
  about its changes. No fork of the coder: that would carry the coder's factory tools, and no user owns its thread.
  The client deletes it when the question is closed
- `tasks.start` without a `tag` gets the requesting login as its tag: the core would fall back to the host's system
  user, which every login shares. Characters the core refuses in a tag segment become `-` (`login_tag`)
- `tasks.remove` of a `done` task with a `merged` commit and a `wave` is refused with 409 `refused`, also with
  `force`: its code stays, since other tasks of the wave may use it
- `tasks.remove` of such a task without a wave: a dry run first refuses with 409 `refused` when
  the task's target is not checked out or lacks the commit, when a revert, merge or rebase is open,
  and when the revert conflicts with later commits or uncommitted changes; then, after the
  core removed the task, `git revert` of that commit in the repo's checkout (`lib.factory_client.factory_revert`). Reverting last
  matters: it rewrites the checkout, which reloads a dev server mid-request
- Another behaviour of its own: after a successful `tasks.remove` it stops the removed task's preview
  (`lib.previews.preview_runtime`, keyed by the result's `removed`), so a refused removal keeps the preview
- `WS /api/factory/changes`: `{"type": "factory_changed", "topics": [...]}` at most once per 500 ms while the factory's
  state changes on disk (`lib.factory_client.factory_changes`, one watch shared by every socket). `topics` (sorted,
  contract change-topics) name what changed; without the key everything may have. Lists re-read on every notice, views of
  one agent, the decided list and the release state on their topics. The client sends nothing; a login without host
  access is refused by the router before the handshake
- `POST /api/factory/images` stores an image for a task's request or message (`lib.factory_client.factory_images`) and answers its
  absolute `{path}`, which the frontend appends to the text: the core takes text only. No png/jpg/gif/webp 400, over 20 MB 413
- A core refusal answers `{"detail": {"code", "message", "detail"?}}` (`detail` the core's hint, e.g. `{"force": true}`)
  with 400 `invalid`, 404 `not_found`, 409 `busy`/`refused`, 500 `failed`; 503 `factory_plugin_missing`; a preview that
  does not stop after the removal 502 `failed`. A code the backend does not know 500, actions that are no object 502
  (`routes/upstream.py` `UPSTREAM_ERRORS`)

Host code execution: `host_access_only`.
"""

import asyncio
from collections.abc import Awaitable
from datetime import datetime
import json
import re
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, Path, Response, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict

from backend.http_plumbing import http_errors
from backend.identity import RequestIdentity, get_request_identity, host_access_only
from backend.routes.deps import get_thread_owners
from backend.websocket_origin import POLICY_VIOLATION, is_allowed_websocket
from lib.factory_client import factory_cli, factory_images, factory_revert
from lib.factory_client.factory_changes import FactoryChanges, Topics
from lib.factory_client.factory_task_code import (
    DiffStart,
    FactoryTaskRef,
    TaskCodeUnavailable,
    TaskDiff,
    require_diffable,
    task_diff,
    task_folder,
)
from lib.factory_client.generated_models import RemovedTask, TaskDiffBase, TaskLocation
from lib.foundation.git import GitError
from lib.previews import preview_runtime
from lib.threads import engine
from lib.threads.thread_owners import ThreadOwners

router = APIRouter(prefix="/api/factory", tags=["factory"], dependencies=[host_access_only("the factory")])

FACTORY_ERROR_STATUS: dict[factory_cli.FactoryErrorCode, int] = {
    "invalid": 400,
    "not_found": 404,
    "busy": 409,
    "refused": 409,
    "failed": 500,
}

TaskId = Annotated[str, Path(pattern=r"^[0-9a-f-]{1,36}$")]


class FactoryCall(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: str
    params: dict[str, Any] = {}
    origin: str | None = None


class FactoryActionSpec(BaseModel):
    """One core action; the core's other keys (`help`, `repair`, ...) pass through unchanged."""

    model_config = ConfigDict(extra="allow")

    summary: str
    params: dict[str, Any]
    mutates: bool


class FactoryActions(BaseModel):
    actions: dict[str, FactoryActionSpec]


class FactoryImage(BaseModel):
    """The stored image's absolute path."""

    path: str


def _error(status: int, code: str, message: str, detail: dict[str, Any] | None = None) -> HTTPException:
    body: dict[str, Any] = {"code": code, "message": message}
    if detail is not None:
        body["detail"] = detail
    return HTTPException(status_code=status, detail=body)


async def factory_result[Result](request: Awaitable[Result]) -> Result:
    """Await a factory call, its refusals as `{"detail": {"code", "message", "detail"?}}`, other failures escape to
    `UPSTREAM_ERRORS`."""
    try:
        return await request
    except factory_cli.FactoryCallError as exc:
        raise _error(FACTORY_ERROR_STATUS[exc.code], exc.code, exc.message, exc.detail) from exc
    except factory_cli.FactoryPluginMissing as exc:
        raise _error(503, "factory_plugin_missing", str(exc)) from exc


async def _task_location(task_id: str | None) -> TaskLocation:
    """Where the code of the task *task_id* (id or unique prefix) is, as the core knows it."""
    answer = await factory_result(factory_cli.factory_call("tasks.get", {"id": task_id}))
    return factory_cli.validated(TaskLocation, answer)


async def _stop_removed_preview(task_id: str) -> None:
    """Stop the preview of the task the core just removed."""
    try:
        await asyncio.to_thread(preview_runtime.stop_preview, task_id)
    except preview_runtime.PreviewError as exc:
        raise _error(502, "failed", f"Task {task_id} was removed, its preview did not stop: {exc}") from exc


async def _commit_to_revert(params: dict[str, Any]) -> tuple[str, str, str] | None:
    """`(repo, commit, target)` of a merged task's code that deleting it must drop, None when there is none.

    A wave's task and a revert that would fail refuse the delete here, before anything is removed."""
    task = await _task_location(params.get("id"))
    commit = task.merged if task.state == "done" else None
    if not commit:
        return None
    if task.wave:
        message = (f"Task {task.id} belongs to a wave, so its code stays and the task was not deleted. "
                   "To take the code out, start a new task")
        raise _error(409, "refused", message)
    assert task.settings is not None, "a merged task has started"
    target = task.settings.branch
    try:
        pending = await asyncio.to_thread(factory_revert.check_revert, task.repo, commit, target)
    except factory_revert.RevertError as exc:
        raise _error(409, "refused", f"{exc}. The task was not deleted") from exc
    return (task.repo, commit, target) if pending else None


async def _revert_after_removal(repo: str, commit: str, target: str) -> None:
    """Revert the commit once the task is gone: the revert rewrites the checkout, which reloads a dev server and
    would cut a request still waiting to delete."""
    try:
        await asyncio.to_thread(factory_revert.revert_merge, repo, commit, target)
    except factory_revert.RevertError as exc:
        raise _error(409, "failed", f"The task was deleted, its code stays: {exc}") from exc


# What the core accepts in one tag segment: a login with anything else would make every start of it fail.
_TAG_SEGMENT_REFUSED = re.compile(r"[^A-Za-z0-9._@+-]")


def login_tag(login: str) -> str:
    """*login* as a one-segment tag: each character the core refuses in a tag replaced by `-`."""
    return _TAG_SEGMENT_REFUSED.sub("-", login)


@router.post("/call")
async def post_call(body: FactoryCall, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Any:  # noqa: ANN401 - the core's JSON, as each action shapes it
    """Run the core action *action* with *params* as the Pi session *origin*, if given; the answer is its result."""
    params = {"tag": login_tag(identity.login)} | body.params if body.action == "tasks.start" else body.params
    revert = await _commit_to_revert(params) if body.action == "tasks.remove" else None
    result = await factory_result(factory_cli.factory_read(body.action, params, origin=body.origin))
    if body.action == "tasks.remove":
        await _stop_removed_preview(factory_cli.validated(RemovedTask, result).removed)
        if revert is not None:
            await _revert_after_removal(*revert)
    return result


@router.get("/read")
async def get_read(action: str, params: str = "{}") -> Response:
    """The answer of one of the lists views read again on every factory change, *params* as JSON.

    A GET, unlike `/call`, so an unchanged answer is a 304 without its megabytes."""
    if action not in factory_cli.SHARED_READS:
        raise _error(400, "invalid", f"{action} is no shared read, call it through /factory/call")
    with http_errors((ValueError, 422, "params is no JSON")):
        parsed_params = json.loads(params)
    if not isinstance(parsed_params, dict):
        raise _error(422, "invalid", "params is no JSON object")
    answer = await factory_result(factory_cli.factory_read(action, parsed_params))
    # As bytes: the core's JSON needs none of the per-value encoding FastAPI does for a returned object
    body = await asyncio.to_thread(json.dumps, answer, ensure_ascii=False, separators=(",", ":"))
    return Response(body, media_type="application/json")


@router.get("/actions", response_model=FactoryActions)
async def get_actions() -> dict[str, Any]:
    """The core's actions: name -> `{summary, params (JSON schema), mutates}`."""
    return {"actions": await factory_result(factory_cli.factory_actions())}


@router.post("/images", response_model=FactoryImage)
async def post_image(file: Annotated[UploadFile, File()]) -> dict[str, str]:
    """Store an image attached to a task's request or message, answer its absolute path."""
    filename = file.filename or ""
    with http_errors((ValueError, 400, None)):
        suffix = factory_images.image_suffix(filename, file.content_type)
    content = await file.read(factory_images.MAX_IMAGE_BYTES + 1)
    if len(content) > factory_images.MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Images are at most 20 MB")
    stored = await asyncio.to_thread(factory_images.store_image, filename, suffix, content, datetime.now())
    return {"path": str(stored)}


_factory_changes = FactoryChanges()


def get_factory_changes() -> FactoryChanges:
    """The process's one watch of the factory's state."""
    return _factory_changes


@router.websocket("/changes")
async def factory_changes_socket(
    websocket: WebSocket, changes: Annotated[FactoryChanges, Depends(get_factory_changes)],
) -> None:
    """Send `factory_changed` with its topics per notice of *changes* until the client leaves."""
    # Refusals accept first: a close before the handshake becomes HTTP 403, and the browser sees 1006 for every case.
    await websocket.accept()
    if not is_allowed_websocket(websocket):
        await websocket.close(code=POLICY_VIOLATION)
        return
    notices: asyncio.Queue[Topics] = asyncio.Queue()
    stop_listening = changes.listen(notices.put_nowait)
    receiving = asyncio.create_task(_until_disconnect(websocket))
    try:
        while not receiving.done():
            notice = asyncio.create_task(notices.get())
            await asyncio.wait({notice, receiving}, return_when=asyncio.FIRST_COMPLETED)
            if not notice.done():
                notice.cancel()
                break
            topics = notice.result()
            named_topics = {} if topics is None else {"topics": sorted(topics)}
            await websocket.send_json({"type": "factory_changed", **named_topics})
    except WebSocketDisconnect:
        pass
    finally:
        stop_listening()
        receiving.cancel()


async def _until_disconnect(websocket: WebSocket) -> None:
    """Read and drop what the client sends until it disconnects."""
    while (await websocket.receive())["type"] != "websocket.disconnect":
        pass


async def factory_task_ref(task_id: str) -> FactoryTaskRef:
    """Where the code of the task *task_id* (id or unique prefix) is, from one core call."""
    task = await _task_location(task_id)
    target = task.settings.branch if task.settings else None
    merged = task.merged if task.state == "done" else None
    return FactoryTaskRef(id=task.id, repo=task.repo, branch=task.branch, target=target, merged=merged)


async def _factory_base(task: FactoryTaskRef, since: DiffStart) -> str | None:
    """The commit the core diffs the task against, None from a factory release that does not name it yet."""
    # The default is left out: a factory release that does not know the parameter refuses it
    start = {"since": "start"} if since == "session" else {}
    core_diff = await factory_result(factory_cli.factory_call("tasks.diff", {"id": task.id} | start))
    return factory_cli.validated(TaskDiffBase, core_diff).base


@router.get("/tasks/{task_id}/diff")
async def get_task_diff(task_id: TaskId, since: DiffStart = "target") -> TaskDiff:
    """The task's own code: a merged task's commit, else its branch or worktree against the core's base for *since*."""
    task = await factory_task_ref(task_id)
    with http_errors((TaskCodeUnavailable, 409, None), (GitError, 500, None)):
        await asyncio.to_thread(require_diffable, task)
        base = None if task.merged else await _factory_base(task, since)
        return await asyncio.to_thread(task_diff, task, base)


@router.post("/tasks/{task_id}/questions")
async def post_task_question(
    task_id: TaskId, owners: Annotated[ThreadOwners, Depends(get_thread_owners)]
) -> engine.ThreadSummary:
    """A thread for one question about the task's changes: it can read the task's folder but not change it."""
    task = await factory_task_ref(task_id)
    with http_errors((TaskCodeUnavailable, 409, None), (GitError, 500, None)):
        folder = await asyncio.to_thread(task_folder, task)
    summary = await engine.create_thread(folder, engine.Deviations())
    try:
        summary = await engine.move_thread(summary.thread_id, folder, read_only=True)
        await asyncio.to_thread(owners.register_side_question, summary.thread_id, summary.thread_id)
    except BaseException:
        await engine.delete_thread(summary.thread_id)
        raise
    return summary
