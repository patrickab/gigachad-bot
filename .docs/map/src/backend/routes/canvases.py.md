# `src/backend/routes/canvases.py`

HTTP and WebSocket API for collaborative canvases: submit edits, read a snapshot, follow new edits.

Several devices can edit one canvas at once: each submits small edits identified by an id, and each follows the accepted edits, over one WebSocket per page for all its canvases. The share-link routes reuse the snapshot, mutation and follow functions for guests, who follow by server-sent events.

Consumes:
- Canvas mutation store: applies edits transactionally and replays the batches after a revision
- The change broker's per-user subscription, which wakes a feed when a document or its share link changes

Provides:
- A mutation id still in the log is not applied again
- A socket whose subscriptions each replay everything after `sinceRevision`, then send each new batch
- A regular `ping` frame on the socket, which belongs to no subscription
- A `resync` frame or event that ends a feed whose follower is below what the log still holds, instead of a partial history
- A refused or broken-off subscription gets an `error` frame and leaves the socket's other subscriptions running
- Reusable mutation, snapshot, follow and SSE functions that take a store or user scope instead of a request
- A follow feed that yields an empty list first and whenever the canvas's share link changes, the moment for a guest's stream to check access again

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
- [`src/lib/content/share_links.py`](../../lib/content/share_links.py.md)
- [`src/lib/storage/changes.py`](../../lib/storage/changes.py.md)

## Imported by

- [`src/backend/routes/share_links.py`](share_links.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`apply_mutations`](#interface-apply_mutations) | function | ×1 | ×1 |  | `src/backend/routes/canvases.py:62-64` |
| [`canvas_snapshot`](#interface-canvas_snapshot) | function | ×1 | ×1 |  | `src/backend/routes/canvases.py:67-71` |
| [`follow_canvas`](#interface-follow_canvas) | function | ×1 | ×1 | Every batch after *since_revision*, then each new one as it is written; raises at once for a missing canvas. | `src/backend/routes/canvases.py:74-109` |
| [`stream_batches`](#interface-stream_batches) | function | ×1 | ×1 |  | `src/backend/routes/canvases.py:112-123` |
| [`ClientFrame`](#interface-ClientFrame) | constant | ×0 | ×0 |  | `src/backend/routes/canvases.py:54` |
| [`SubscribeFrame`](#interface-SubscribeFrame) | class | ×0 | ×0 |  | `src/backend/routes/canvases.py:42-46` |
| [`UnsubscribeFrame`](#interface-UnsubscribeFrame) | class | ×0 | ×0 |  | `src/backend/routes/canvases.py:49-51` |
| [`canvas_socket`](#interface-canvas_socket) | function | ×0 | ×0 | Stream the new batches of every canvas a page follows; `id` is the client's name for one subscription. | `src/backend/routes/canvases.py:176-191` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/canvases.py:37` |
| [`read_canvas_snapshot`](#interface-read_canvas_snapshot) | function | ×0 | ×0 |  | `src/backend/routes/canvases.py:204-210` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/canvases.py:39` |
| [`submit_mutations`](#interface-submit_mutations) | function | ×0 | ×0 |  | `src/backend/routes/canvases.py:195-200` |

<a id="interface-apply_mutations"></a>

**`apply_mutations`** · `src/backend/routes/canvases.py:62-64` · function · ×1 files · ×1 uses

```python
async def apply_mutations(store: CanvasMutationStore, canvas_key: str, request: CanvasMutationBatchRequest) -> dict[str, int]
```

<a id="interface-canvas_snapshot"></a>

**`canvas_snapshot`** · `src/backend/routes/canvases.py:67-71` · function · ×1 files · ×1 uses

```python
async def canvas_snapshot(store: CanvasMutationStore, canvas_key: str, *, packed: bool = False) -> dict[str, Any]
```

<a id="interface-follow_canvas"></a>

**`follow_canvas`** · `src/backend/routes/canvases.py:74-109` · function · ×1 files · ×1 uses

```python
async def follow_canvas(
    scope: UserScope, canvas_key: str, since_revision: int
) -> AsyncGenerator[list[CanvasBatch] | None]
```

Every batch after *since_revision*, then each new one as it is written; raises at once for a missing canvas.

- A None ends the feed: the log no longer holds every batch the follower is missing, so it must load the canvas again
- An empty list comes first, and whenever the canvas's share link changes: a guest's access is to be checked again

<a id="interface-stream_batches"></a>

**`stream_batches`** · `src/backend/routes/canvases.py:112-123` · function · ×1 files · ×1 uses

```python
def stream_batches(updates: AsyncGenerator[list[CanvasBatch] | None]) -> EventSourceResponse
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `src/backend/routes/canvases.py:54` · constant · ×0 files · ×0 uses

```python
ClientFrame
```

<a id="interface-SubscribeFrame"></a>

**`SubscribeFrame`** · `src/backend/routes/canvases.py:42-46` · class · ×0 files · ×0 uses

```python
class SubscribeFrame(BaseModel)
```

<a id="interface-UnsubscribeFrame"></a>

**`UnsubscribeFrame`** · `src/backend/routes/canvases.py:49-51` · class · ×0 files · ×0 uses

```python
class UnsubscribeFrame(BaseModel)
```

<a id="interface-canvas_socket"></a>

**`canvas_socket`** · `src/backend/routes/canvases.py:176-191` · function · ×0 files · ×0 uses

```python
async def canvas_socket(websocket: WebSocket, scope: UserScope = Depends(get_user_scope)) -> None
```

Stream the new batches of every canvas a page follows; `id` is the client's name for one subscription.

- Client frames: `SubscribeFrame` and `UnsubscribeFrame`. Any other closes the socket
- `{type: "subscribed", id}`, then `{type: "batch", id, batch}` for every batch after `sinceRevision`, without a gap
- `{type: "error", id, status, message}` ends one subscription: subscribe again from the last revision received
- `{type: "resync", id}` ends it too: load the snapshot again and subscribe from its revision
- `{type: "ping"}`, the regular heartbeat, belongs to no subscription

<a id="interface-log"></a>

**`log`** · `src/backend/routes/canvases.py:37` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-read_canvas_snapshot"></a>

**`read_canvas_snapshot`** · `src/backend/routes/canvases.py:204-210` · function · ×0 files · ×0 uses

```python
async def read_canvas_snapshot(
    canvas_key: str,
    store: CanvasMutationStore = Depends(get_canvas_store),
    *,
    packed: bool = False,
) -> dict[str, Any]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/canvases.py:39` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-submit_mutations"></a>

**`submit_mutations`** · `src/backend/routes/canvases.py:195-200` · function · ×0 files · ×0 uses

```python
async def submit_mutations(
    canvas_key: str,
    request: CanvasMutationBatchRequest,
    store: CanvasMutationStore = Depends(get_canvas_store),
) -> dict[str, int]
```
