# `src/backend/routes/canvases.py`

HTTP and SSE adapters for transactional collaborative canvas mutations.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/backend/sync.py`](../sync.py.md)
- [`src/lib/canvas_store.py`](../../lib/canvas_store.py.md)
- [`src/lib/changes.py`](../../lib/changes.py.md)

## Imported by

- [`src/backend/routes/share_links.py`](share_links.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`apply_mutations`](#interface-apply_mutations) | function | ×1 | ×1 | Atomically apply unseen ID-keyed mutations; acknowledge the revision holding them. | `src/backend/routes/canvases.py:44-47` |
| [`canvas_snapshot`](#interface-canvas_snapshot) | function | ×1 | ×1 | The canonical materialized canvas with the revision that produced it. | `src/backend/routes/canvases.py:50-53` |
| [`follow_canvas`](#interface-follow_canvas) | function | ×1 | ×1 | Lists of new batches: those after ``since_revision``, then the new ones on every change to this canvas. | `src/backend/routes/canvases.py:56-83` |
| [`stream_batches`](#interface-stream_batches) | function | ×1 | ×1 |  | `src/backend/routes/canvases.py:86-93` |
| [`read_canvas_snapshot`](#interface-read_canvas_snapshot) | function | ×0 | ×0 |  | `src/backend/routes/canvases.py:115-119` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/canvases.py:36` |
| [`stream_canvas`](#interface-stream_canvas) | function | ×0 | ×0 |  | `src/backend/routes/canvases.py:106-111` |
| [`submit_mutations`](#interface-submit_mutations) | function | ×0 | ×0 |  | `src/backend/routes/canvases.py:97-102` |

<a id="interface-apply_mutations"></a>

**`apply_mutations`** · `src/backend/routes/canvases.py:44-47` · function · ×1 files · ×1 uses

```python
async def apply_mutations(store: CanvasMutationStore, canvas_key: str, request: CanvasMutationBatchRequest) -> dict[str, int]
```

Atomically apply unseen ID-keyed mutations; acknowledge the revision holding them.

<a id="interface-canvas_snapshot"></a>

**`canvas_snapshot`** · `src/backend/routes/canvases.py:50-53` · function · ×1 files · ×1 uses

```python
async def canvas_snapshot(store: CanvasMutationStore, canvas_key: str) -> dict[str, Any]
```

The canonical materialized canvas with the revision that produced it.

<a id="interface-follow_canvas"></a>

**`follow_canvas`** · `src/backend/routes/canvases.py:56-83` · function · ×1 files · ×1 uses

```python
async def follow_canvas(scope: UserScope, canvas_key: str, since_revision: int) -> AsyncGenerator[list[CanvasBatch]]
```

Lists of new batches: those after ``since_revision``, then the new ones on every change to this canvas.

The first replay runs before this returns, so a missing canvas fails the request instead of the stream.

<a id="interface-stream_batches"></a>

**`stream_batches`** · `src/backend/routes/canvases.py:86-93` · function · ×1 files · ×1 uses

```python
def stream_batches(updates: AsyncGenerator[list[CanvasBatch]]) -> EventSourceResponse
```

<a id="interface-read_canvas_snapshot"></a>

**`read_canvas_snapshot`** · `src/backend/routes/canvases.py:115-119` · function · ×0 files · ×0 uses

```python
async def read_canvas_snapshot(
    canvas_key: str,
    store: CanvasMutationStore = Depends(get_canvas_store),
) -> dict[str, Any]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/canvases.py:36` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-stream_canvas"></a>

**`stream_canvas`** · `src/backend/routes/canvases.py:106-111` · function · ×0 files · ×0 uses

```python
async def stream_canvas(
    canvas_key: str,
    sinceRevision: int = Query(default=0, ge=0),
    scope: UserScope = Depends(get_user_scope),
) -> EventSourceResponse
```

<a id="interface-submit_mutations"></a>

**`submit_mutations`** · `src/backend/routes/canvases.py:97-102` · function · ×0 files · ×0 uses

```python
async def submit_mutations(
    canvas_key: str,
    request: CanvasMutationBatchRequest,
    store: CanvasMutationStore = Depends(get_canvas_store),
) -> dict[str, int]
```
