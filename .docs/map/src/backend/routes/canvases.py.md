# `src/backend/routes/canvases.py`

HTTP and WebSocket API for collaborative canvases: submit edits, read a snapshot, follow new edits.

Several devices can edit one canvas at once: each submits small edits identified by an id, and each follows the accepted edits, over one WebSocket per page for all its canvases. The share-link routes reuse the snapshot, mutation and follow functions for guests, who follow by server-sent events.

Consumes:
- Canvas mutation store: applies edits transactionally and replays the batches after a revision
- The change broker's per-user subscription, which wakes a feed when a document changes

Provides:
- A mutation id still in the log is not applied again
- A socket whose subscriptions each replay everything after `sinceRevision`, then send each new batch
- A `resync` frame or event that ends a feed whose follower is below what the log still holds, instead of a partial history
- A refused or broken-off subscription gets an `error` frame and leaves the socket's other subscriptions running
- Reusable mutation, snapshot, follow and SSE functions that take a store or user scope instead of a request

Invariants:
- A feed replays again after subscribing, which closes the gap between the first replay and the subscription
- The first replay runs before a feed starts, so a missing canvas is refused before `subscribed`
- Each subscription's access is the check of its own canvas key in the login's user scope

Facts:
- The socket checks the origin itself, CORS does not cover WebSockets
- A frame of no known shape closes the socket
- Snapshots leave out unset fields: `viewport` appears only when the stored canvas has one
- The SSE `resync` event carries `{}` because a browser drops an event without data
- An invalid mutation or an invalid stored snapshot answers 422

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/backend/sync.py`](../sync.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/content/canvas_store.py`](../../lib/content/canvas_store.py.md)
- [`src/lib/storage/changes.py`](../../lib/storage/changes.py.md)

## Imported by

- [`src/backend/routes/share_links.py`](share_links.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`apply_mutations`](#interface-apply_mutations) | function | ×1 | ×1 | Atomically apply unseen ID-keyed mutations; acknowledge the revision holding them. | `src/backend/routes/canvases.py:78-81` |
| [`canvas_snapshot`](#interface-canvas_snapshot) | function | ×1 | ×1 | The canonical materialized canvas with the revision that produced it, its ink as `with_packed_points` when *packed*. | `src/backend/routes/canvases.py:84-89` |
| [`follow_canvas`](#interface-follow_canvas) | function | ×1 | ×1 | Lists of new batches: those after ``since_revision``, then the new ones on every change to this canvas. | `src/backend/routes/canvases.py:92-123` |
| [`stream_batches`](#interface-stream_batches) | function | ×1 | ×1 |  | `src/backend/routes/canvases.py:126-137` |
| [`ClientFrame`](#interface-ClientFrame) | constant | ×0 | ×0 |  | `src/backend/routes/canvases.py:70` |
| [`SubscribeFrame`](#interface-SubscribeFrame) | class | ×0 | ×0 |  | `src/backend/routes/canvases.py:58-62` |
| [`UnsubscribeFrame`](#interface-UnsubscribeFrame) | class | ×0 | ×0 |  | `src/backend/routes/canvases.py:65-67` |
| [`canvas_socket`](#interface-canvas_socket) | function | ×0 | ×0 | Refuse untrusted origins, the login is the one `get_user_scope` requires. | `src/backend/routes/canvases.py:191-198` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/canvases.py:53` |
| [`read_canvas_snapshot`](#interface-read_canvas_snapshot) | function | ×0 | ×0 |  | `src/backend/routes/canvases.py:211-217` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/canvases.py:55` |
| [`submit_mutations`](#interface-submit_mutations) | function | ×0 | ×0 |  | `src/backend/routes/canvases.py:202-207` |

<a id="interface-apply_mutations"></a>

**`apply_mutations`** · `src/backend/routes/canvases.py:78-81` · function · ×1 files · ×1 uses

```python
async def apply_mutations(store: CanvasMutationStore, canvas_key: str, request: CanvasMutationBatchRequest) -> dict[str, int]
```

Atomically apply unseen ID-keyed mutations; acknowledge the revision holding them.

<a id="interface-canvas_snapshot"></a>

**`canvas_snapshot`** · `src/backend/routes/canvases.py:84-89` · function · ×1 files · ×1 uses

```python
async def canvas_snapshot(store: CanvasMutationStore, canvas_key: str, *, packed: bool = False) -> dict[str, Any]
```

The canonical materialized canvas with the revision that produced it, its ink as `with_packed_points` when *packed*.

<a id="interface-follow_canvas"></a>

**`follow_canvas`** · `src/backend/routes/canvases.py:92-123` · function · ×1 files · ×1 uses

```python
async def follow_canvas(
    scope: UserScope, canvas_key: str, since_revision: int
) -> AsyncGenerator[list[CanvasBatch] | None]
```

Lists of new batches: those after ``since_revision``, then the new ones on every change to this canvas.

None ends the feed: the log no longer holds every batch the follower is missing.
The first replay runs before this returns, so a missing canvas fails the request instead of the stream.

<a id="interface-stream_batches"></a>

**`stream_batches`** · `src/backend/routes/canvases.py:126-137` · function · ×1 files · ×1 uses

```python
def stream_batches(updates: AsyncGenerator[list[CanvasBatch] | None]) -> EventSourceResponse
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `src/backend/routes/canvases.py:70` · constant · ×0 files · ×0 uses

```python
ClientFrame
```

<a id="interface-SubscribeFrame"></a>

**`SubscribeFrame`** · `src/backend/routes/canvases.py:58-62` · class · ×0 files · ×0 uses

```python
class SubscribeFrame(BaseModel)
```

<a id="interface-UnsubscribeFrame"></a>

**`UnsubscribeFrame`** · `src/backend/routes/canvases.py:65-67` · class · ×0 files · ×0 uses

```python
class UnsubscribeFrame(BaseModel)
```

<a id="interface-canvas_socket"></a>

**`canvas_socket`** · `src/backend/routes/canvases.py:191-198` · function · ×0 files · ×0 uses

```python
async def canvas_socket(websocket: WebSocket, scope: UserScope = Depends(get_user_scope)) -> None
```

Refuse untrusted origins, the login is the one `get_user_scope` requires.

<a id="interface-log"></a>

**`log`** · `src/backend/routes/canvases.py:53` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-read_canvas_snapshot"></a>

**`read_canvas_snapshot`** · `src/backend/routes/canvases.py:211-217` · function · ×0 files · ×0 uses

```python
async def read_canvas_snapshot(
    canvas_key: str,
    store: CanvasMutationStore = Depends(get_canvas_store),
    *,
    packed: bool = False,
) -> dict[str, Any]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/canvases.py:55` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-submit_mutations"></a>

**`submit_mutations`** · `src/backend/routes/canvases.py:202-207` · function · ×0 files · ×0 uses

```python
async def submit_mutations(
    canvas_key: str,
    request: CanvasMutationBatchRequest,
    store: CanvasMutationStore = Depends(get_canvas_store),
) -> dict[str, int]
```
