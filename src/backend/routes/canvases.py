"""HTTP, SSE and WebSocket adapters for transactional collaborative canvas mutations.

`WS /api/canvases/ws` carries the batches of every canvas one page of a signed-in user follows. Text frames carry JSON,
`id` is the client's name for one subscription:

- client -> server: `{"type": "subscribe", "id", "canvasKey", "sinceRevision"}` and `{"type": "unsubscribe", "id"}`.
  A frame of neither shape closes the socket
- server -> client: `{"type": "subscribed", "id"}`, then `{"type": "batch", "id", "batch"}` for every batch after
  `sinceRevision`, gapless. `{"type": "error", "id", "status", "message"}` ends that subscription alone: the canvas was
  refused or its feed broke off, and the client subscribes again from the last revision it got.
  `{"type": "resync", "id"}` ends it too: the log no longer reaches back to the client's revision, so it loads the
  snapshot again and subscribes from that one

`follow_canvas` and `stream_batches` also serve a share link's SSE stream (`share_links`).

- Snapshot routes (here and in `share_links`) answer with `response_model_exclude_unset`: a document's `viewport`
  appears only when the stored canvas has one
"""

from __future__ import annotations

import asyncio
from contextlib import aclosing, suppress
import json
import logging
from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from sse_starlette.sse import EventSourceResponse

from backend.http_plumbing import http_errors, live_stream
from backend.routes.deps import get_canvas_store, get_user_scope
from backend.routes.schemas import CanvasMutationBatchRequest, CanvasRevision, CanvasSnapshot
from backend.sync import get_change_broker
from backend.websocket_origin import POLICY_VIOLATION, is_allowed_websocket
from lib.content.canvas_store import (
    CanvasMutation,
    CanvasMutationStore,
    CanvasNotFound,
    InvalidCanvasMutation,
    InvalidCanvasSnapshot,
    normalize_canvas_key,
    with_packed_points,
)
from lib.storage.changes import UserScope

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable

    from lib.content.canvas_store import CanvasBatch

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/canvases", tags=["canvases"])


class SubscribeFrame(BaseModel):
    type: Literal["subscribe"]
    id: int
    canvasKey: str
    sinceRevision: int = Field(ge=0)


class UnsubscribeFrame(BaseModel):
    type: Literal["unsubscribe"]
    id: int


ClientFrame = TypeAdapter[SubscribeFrame | UnsubscribeFrame](SubscribeFrame | UnsubscribeFrame)


async def _call[T](function: Callable[..., T], *args: object) -> T:
    with http_errors((CanvasNotFound, 404, "Canvas not found"), ((InvalidCanvasMutation, InvalidCanvasSnapshot), 422, None)):
        return await asyncio.to_thread(function, *args)


async def apply_mutations(store: CanvasMutationStore, canvas_key: str, request: CanvasMutationBatchRequest) -> dict[str, int]:
    """Atomically apply unseen ID-keyed mutations; acknowledge the revision holding them."""
    mutations = [CanvasMutation(m.mutationId, m.kind, m.entity, m.id, m.value) for m in request.mutations]
    return {"revision": await _call(store.apply, canvas_key, mutations)}


async def canvas_snapshot(store: CanvasMutationStore, canvas_key: str, *, packed: bool = False) -> dict[str, Any]:
    """The canonical materialized canvas with the revision that produced it, its ink as `with_packed_points` when *packed*."""
    document, revision = await _call(store.snapshot, canvas_key)
    if packed:
        document = await asyncio.to_thread(with_packed_points, document)
    return {"revision": revision, "document": document}


async def follow_canvas(
    scope: UserScope, canvas_key: str, since_revision: int
) -> AsyncGenerator[list[CanvasBatch] | None]:
    """Lists of new batches: those after ``since_revision``, then the new ones on every change to this canvas.

    None ends the feed: the log no longer holds every batch the follower is missing.
    The first replay runs before this returns, so a missing canvas fails the request instead of the stream.
    """
    store = CanvasMutationStore(scope)
    first = await _call(store.replay, canvas_key, since_revision)
    key = normalize_canvas_key(canvas_key)

    async def updates() -> AsyncGenerator[list[CanvasBatch] | None]:
        async with get_change_broker().subscribe(scope.user_id) as live:
            delivered, batches = since_revision, first
            while batches is not None:
                if batches:
                    yield batches
                    delivered = batches[-1].revision
                # Replaying after subscribing closes the gap to the previous replay.
                batches = await asyncio.to_thread(store.replay, key, delivered)
                if batches != []:
                    continue
                # Block until this canvas changes. The loop ends only when the broker closes the subscription, which ends the stream.
                async for change in live:
                    if change.get("resource_kind") == "document" and change.get("resource_key") == key:
                        break
                else:
                    return
            yield None

    return updates()


def stream_batches(updates: AsyncGenerator[list[CanvasBatch] | None]) -> EventSourceResponse:
    async def events() -> AsyncIterator[dict[str, str]]:
        async with aclosing(updates):
            async for batches in updates:
                if batches is None:
                    # A browser drops an event without data.
                    yield {"event": "resync", "data": "{}"}
                    return
                for batch in batches:
                    yield {"event": "batch", "data": json.dumps(batch.event_data())}

    return live_stream(events())


async def _feed_subscription(
    send: Callable[[dict[str, Any]], Awaitable[None]], scope: UserScope, frame: SubscribeFrame
) -> None:
    """Send one subscription's batches until it is cancelled, or an `error` frame once its feed cannot go on."""
    error = {"type": "error", "id": frame.id, "status": 503, "message": "Canvas feed ended"}
    try:
        updates = await follow_canvas(scope, frame.canvasKey, frame.sinceRevision)
        await send({"type": "subscribed", "id": frame.id})
        async with aclosing(updates):
            async for batches in updates:
                if batches is None:
                    await send({"type": "resync", "id": frame.id})
                    return
                for batch in batches:
                    await send({"type": "batch", "id": frame.id, "batch": batch.event_data()})
    except WebSocketDisconnect:
        return  # the browser left while a frame was on its way: nothing broke off and nobody reads an error
    except HTTPException as refusal:
        error |= {"status": refusal.status_code, "message": refusal.detail}
    except Exception:
        log.exception("The feed of canvas %s broke off", frame.canvasKey)
    await send(error)


async def _serve(websocket: WebSocket, scope: UserScope) -> None:
    """Run one feed task per subscription until the browser leaves."""
    feeds: dict[int, asyncio.Task[None]] = {}
    sending = asyncio.Lock()

    async def send(frame: dict[str, Any]) -> None:
        async with sending:
            await websocket.send_json(frame)

    try:
        async for text in websocket.iter_text():
            try:
                frame = ClientFrame.validate_json(text)
            except ValidationError:
                await websocket.close(code=status.WS_1003_UNSUPPORTED_DATA)
                return
            if previous := feeds.pop(frame.id, None):
                previous.cancel()
            if isinstance(frame, SubscribeFrame):
                feeds[frame.id] = asyncio.create_task(_feed_subscription(send, scope, frame))
    finally:
        for feed in feeds.values():
            feed.cancel()
        await asyncio.gather(*feeds.values(), return_exceptions=True)


@router.websocket("/ws")
async def canvas_socket(websocket: WebSocket, scope: UserScope = Depends(get_user_scope)) -> None:
    """Refuse untrusted origins, the login is the one `get_user_scope` requires."""
    if not is_allowed_websocket(websocket):
        await websocket.close(code=POLICY_VIOLATION)
        return
    await websocket.accept()
    with suppress(WebSocketDisconnect):
        await _serve(websocket, scope)


@router.post("/{canvas_key:path}/mutations", response_model=CanvasRevision)
async def submit_mutations(
    canvas_key: str,
    request: CanvasMutationBatchRequest,
    store: CanvasMutationStore = Depends(get_canvas_store),
) -> dict[str, int]:
    return await apply_mutations(store, canvas_key, request)


@router.get("/{canvas_key:path}", response_model=CanvasSnapshot, response_model_exclude_unset=True)
async def read_canvas_snapshot(
    canvas_key: str,
    store: CanvasMutationStore = Depends(get_canvas_store),
    *,
    packed: bool = False,
) -> dict[str, Any]:
    return await canvas_snapshot(store, canvas_key, packed=packed)
