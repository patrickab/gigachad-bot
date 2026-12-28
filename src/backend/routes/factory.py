"""`/api/factory/*`: the factory's actions, change notices and task code, for logins with host access.

- A refusal of the factory answers `{"detail": {"code", "message", "detail"?}}` with the status of `FACTORY_ERROR_STATUS`
- A missing factory is 503 `factory_plugin_missing`
"""

import asyncio
from collections.abc import Awaitable
from dataclasses import dataclass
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
    """One action; the factory's other keys (`help`, `repair`, ...) pass through unchanged."""

    model_config = ConfigDict(extra="allow")

    summary: str
    params: dict[str, Any]
    mutates: bool


class FactoryActions(BaseModel):
    actions: dict[str, FactoryActionSpec]


class FactoryImage(BaseModel):
    path: str


def _error(status: int, code: str, message: str, detail: dict[str, Any] | None = None) -> HTTPException:
    body: dict[str, Any] = {"code": code, "message": message}
    if detail is not None:
        body["detail"] = detail
    return HTTPException(status_code=status, detail=body)


async def factory_result[Result](request: Awaitable[Result]) -> Result:
    """Await a factory call and answer its refusal as an HTTP error that carries the factory's code."""
    try:
        return await request
    except factory_cli.FactoryCallError as exc:
        raise _error(FACTORY_ERROR_STATUS[exc.code], exc.code, exc.message, exc.detail) from exc
    except factory_cli.FactoryCliMissing as exc:
        raise _error(503, "factory_plugin_missing", str(exc)) from exc


async def _task_location(task_id: str | None) -> TaskLocation:
    """Where the code of the task *task_id* (id or unique prefix) is, as the core knows it."""
    answer = await factory_result(factory_cli.factory_call("tasks.get", {"id": task_id}))
    return factory_cli.validated(TaskLocation, answer)


async def _stop_removed_preview(task_id: str) -> None:
    try:
        await asyncio.to_thread(preview_runtime.stop_preview, task_id)
    except preview_runtime.PreviewError as exc:
        raise _error(502, "failed", f"Task {task_id} was removed, its preview did not stop: {exc}") from exc


@dataclass(frozen=True)
class _MergedCommit:
    repo: str
    commit: str
    target: str


async def _commit_to_revert(params: dict[str, Any]) -> _MergedCommit | None:
    """The commit that removing the task must take out of its target, None when there is none.

    Refuses the removal of a wave's merged task, whose code others may use, and one whose revert would fail."""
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
    return _MergedCommit(task.repo, commit, target) if pending else None


async def _revert_after_removal(merged: _MergedCommit) -> None:
    # Last, since it rewrites the checkout: a development server reloads then and would cut the removal.
    try:
        await asyncio.to_thread(factory_revert.revert_merge, merged.repo, merged.commit, merged.target)
    except factory_revert.RevertError as exc:
        raise _error(409, "failed", f"The task was deleted, its code stays: {exc}") from exc


# The factory refuses a tag with such a character, and a login may hold one.
_TAG_SEGMENT_REFUSED = re.compile(r"[^A-Za-z0-9._@+-]")


def login_tag(login: str) -> str:
    """*login* as a tag the factory accepts."""
    return _TAG_SEGMENT_REFUSED.sub("-", login)


@router.post("/call")
async def post_call(body: FactoryCall, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Any:  # noqa: ANN401 - the core's JSON, as each action shapes it
    """Run the factory's *action* with *params*, for the Pi session *origin* if given, and answer its result.

    - `tasks.start` without a tag gets the login as its tag
    - `tasks.remove` also stops the task's preview and reverts its merged commit. It answers 409 and removes nothing
      for a merged task of a wave or when the revert would not apply
    """
    # Without a tag the factory would take the host's system user, which every login shares.
    params = {"tag": login_tag(identity.login)} | body.params if body.action == "tasks.start" else body.params
    revert = await _commit_to_revert(params) if body.action == "tasks.remove" else None
    result = await factory_result(factory_cli.factory_read(body.action, params, origin=body.origin))
    if body.action == "tasks.remove":
        await _stop_removed_preview(factory_cli.validated(RemovedTask, result).removed)
        if revert is not None:
            await _revert_after_removal(revert)
    return result


@router.get("/read")
async def get_read(action: str, params: str = "{}") -> Response:
    """The answer of a shared read, with *params* as JSON; 304 while it is unchanged, 400 for any other action."""
    if action not in factory_cli.SHARED_READS:
        raise _error(400, "invalid", f"{action} is no shared read, call it through /factory/call")
    with http_errors((ValueError, 422, "params is no JSON")):
        parsed_params = json.loads(params)
    if not isinstance(parsed_params, dict):
        raise _error(422, "invalid", "params is no JSON object")
    answer = await factory_result(factory_cli.factory_read(action, parsed_params))
    # As bytes: the megabytes of JSON need none of the encoding FastAPI does per value of a returned object.
    body = await asyncio.to_thread(json.dumps, answer, ensure_ascii=False, separators=(",", ":"))
    return Response(body, media_type="application/json")


@router.get("/actions", response_model=FactoryActions)
async def get_actions() -> dict[str, Any]:
    """The factory's actions by name; `params` is a JSON schema."""
    return {"actions": await factory_result(factory_cli.factory_actions())}


@router.post("/images", response_model=FactoryImage)
async def post_image(file: Annotated[UploadFile, File()]) -> dict[str, str]:
    """Store an image attached to a task's request or message and answer its path. At most 20 MB of png, jpg, gif or webp."""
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
    return _factory_changes


@router.websocket("/changes")
async def factory_changes_socket(
    websocket: WebSocket, changes: Annotated[FactoryChanges, Depends(get_factory_changes)],
) -> None:
    """Send `{"type": "factory_changed", "topics": [...]}` on every change; without `topics` everything may have changed."""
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
    """Where the code of the task *task_id*, an id or its unique prefix, is."""
    task = await _task_location(task_id)
    target = task.settings.branch if task.settings else None
    merged = task.merged if task.state == "done" else None
    return FactoryTaskRef(id=task.id, repo=task.repo, branch=task.branch, target=target, merged=merged)


async def _factory_base(task: FactoryTaskRef, since: DiffStart) -> str | None:
    # Older factory releases answer no `base` and refuse the parameter `since`, so its default is left out.
    start = {"since": "start"} if since == "session" else {}
    core_diff = await factory_result(factory_cli.factory_call("tasks.diff", {"id": task.id} | start))
    return factory_cli.validated(TaskDiffBase, core_diff).base


@router.get("/tasks/{task_id}/diff")
async def get_task_diff(task_id: TaskId, since: DiffStart = "target") -> TaskDiff:
    """The task's own changes, uncommitted ones included; a merged task's are those of its commit."""
    task = await factory_task_ref(task_id)
    with http_errors((TaskCodeUnavailable, 409, None), (GitError, 500, None)):
        await asyncio.to_thread(require_diffable, task)
        base = None if task.merged else await _factory_base(task, since)
        return await asyncio.to_thread(task_diff, task, base)


@router.post("/tasks/{task_id}/questions")
async def post_task_question(
    task_id: TaskId, owners: Annotated[ThreadOwners, Depends(get_thread_owners)]
) -> engine.ThreadSummary:
    """Start a hidden thread for one question about the task's changes, which can read its folder but not change it."""
    # No fork of the coder's thread: it would carry the coder's factory tools, and no user owns it.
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
