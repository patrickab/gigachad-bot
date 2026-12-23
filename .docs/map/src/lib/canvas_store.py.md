# `src/lib/canvas_store.py`

Transactional authority for collaborative ``.canvas`` mutation batches.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/references.py`](references.py.md)

## Imported by

- [`src/backend/routes/canvases.py`](../backend/routes/canvases.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/schemas.py`](../backend/routes/schemas.py.md)
- [`src/backend/routes/share_links.py`](../backend/routes/share_links.py.md)
- [`src/lib/share_links.py`](share_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasMutationStore`](#interface-CanvasMutationStore) | class | ×3 | ×9 | Serialize one user's canvas mutations and materialize them atomically. | `src/lib/canvas_store.py:185-285` |
| [`CanvasBatch`](#interface-CanvasBatch) | class | ×2 | ×5 |  | `src/lib/canvas_store.py:70-80` |
| [`CanvasMutation`](#interface-CanvasMutation) | class | ×1 | ×1 |  | `src/lib/canvas_store.py:50-66` |
| [`CanvasNotFound`](#interface-CanvasNotFound) | class | ×1 | ×1 | The authenticated user does not own the requested canvas snapshot. | `src/lib/canvas_store.py:37-38` |
| [`Entity`](#interface-Entity) | constant | ×1 | ×1 |  | `src/lib/canvas_store.py:23` |
| [`InvalidCanvasMutation`](#interface-InvalidCanvasMutation) | class | ×1 | ×1 | A mutation would violate the canvas's ID-keyed entity invariant. | `src/lib/canvas_store.py:45-46` |
| [`InvalidCanvasSnapshot`](#interface-InvalidCanvasSnapshot) | class | ×1 | ×1 | A stored canvas cannot be safely materialized as a mutation target. | `src/lib/canvas_store.py:41-42` |
| [`MutationKind`](#interface-MutationKind) | constant | ×1 | ×1 |  | `src/lib/canvas_store.py:24` |
| [`is_canvas_key`](#interface-is_canvas_key) | function | ×1 | ×1 |  | `src/lib/canvas_store.py:94-95` |
| [`normalize_canvas_key`](#interface-normalize_canvas_key) | function | ×1 | ×1 | Return a logical canvas key, rejecting paths outside document storage. | `src/lib/canvas_store.py:83-91` |
| [`CanvasError`](#interface-CanvasError) | class | ×0 | ×0 | Base error for the canvas mutation module. | `src/lib/canvas_store.py:33-34` |
| [`canonical_snapshot`](#interface-canonical_snapshot) | function | ×0 | ×0 | Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else. | `src/lib/canvas_store.py:119-152` |

<a id="interface-CanvasMutationStore"></a>

**`CanvasMutationStore`** · `src/lib/canvas_store.py:185-285` · class · ×3 files · ×9 uses

```python
class CanvasMutationStore
```

Serialize one user's canvas mutations and materialize them atomically.

<a id="interface-CanvasBatch"></a>

**`CanvasBatch`** · `src/lib/canvas_store.py:70-80` · class · ×2 files · ×5 uses

```python
class CanvasBatch
```

<a id="interface-CanvasMutation"></a>

**`CanvasMutation`** · `src/lib/canvas_store.py:50-66` · class · ×1 files · ×1 uses

```python
class CanvasMutation
```

<a id="interface-CanvasNotFound"></a>

**`CanvasNotFound`** · `src/lib/canvas_store.py:37-38` · class · ×1 files · ×1 uses

```python
class CanvasNotFound(CanvasError)
```

The authenticated user does not own the requested canvas snapshot.

<a id="interface-Entity"></a>

**`Entity`** · `src/lib/canvas_store.py:23` · constant · ×1 files · ×1 uses

```python
Entity
```

<a id="interface-InvalidCanvasMutation"></a>

**`InvalidCanvasMutation`** · `src/lib/canvas_store.py:45-46` · class · ×1 files · ×1 uses

```python
class InvalidCanvasMutation(CanvasError)
```

A mutation would violate the canvas's ID-keyed entity invariant.

<a id="interface-InvalidCanvasSnapshot"></a>

**`InvalidCanvasSnapshot`** · `src/lib/canvas_store.py:41-42` · class · ×1 files · ×1 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

A stored canvas cannot be safely materialized as a mutation target.

<a id="interface-MutationKind"></a>

**`MutationKind`** · `src/lib/canvas_store.py:24` · constant · ×1 files · ×1 uses

```python
MutationKind
```

<a id="interface-is_canvas_key"></a>

**`is_canvas_key`** · `src/lib/canvas_store.py:94-95` · function · ×1 files · ×1 uses

```python
def is_canvas_key(key: str) -> bool
```

<a id="interface-normalize_canvas_key"></a>

**`normalize_canvas_key`** · `src/lib/canvas_store.py:83-91` · function · ×1 files · ×1 uses

```python
def normalize_canvas_key(canvas_key: str) -> str
```

Return a logical canvas key, rejecting paths outside document storage.

<a id="interface-CanvasError"></a>

**`CanvasError`** · `src/lib/canvas_store.py:33-34` · class · ×0 files · ×0 uses

```python
class CanvasError(RuntimeError)
```

Base error for the canvas mutation module.

<a id="interface-canonical_snapshot"></a>

**`canonical_snapshot`** · `src/lib/canvas_store.py:119-152` · function · ×0 files · ×0 uses

```python
def canonical_snapshot(content: bytes) -> dict[str, Any]
```

Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else.
