# `src/lib/canvas_store.py`

Saves edits to drawing canvases so that several devices can work on the same canvas at once.

Devices send small batches of changes (strokes, frames, attachments, text boxes) instead of the whole canvas. Each accepted batch becomes a numbered revision in a log, is applied to the stored canvas in the same transaction, and wakes the other devices, which replay the log from the revision they have.

Consumes:
- The canvas file in the `documents` table and the log in `canvas_mutations`
- The shared codec of stored JSON documents, for reading and writing the canvas
- The per-user change log, whose broker wakes the canvas streams

Provides:
- The current canvas together with the revision that produced it
- All batches after a given revision, in order
- Safe retries: a mutation sent again is answered with the revision it first landed at

Invariants:
- The lock on the document row serializes all writers of a canvas
- The log entries, the stored canvas and the change-log row commit together
- Every entity has an id unique within its collection
- A stored canvas that is not valid version 1 JSON is refused, never overwritten
- Top-level fields this version does not know survive a write; the snapshot routes leave them out through their response model

Facts:
- Ids missing from older canvases are derived from content and position with stdlib `json` text, so every read agrees with what the first saved batch writes; another serializer would change the ids
- Older canvases with `pages`, `imageEmbeds` and `pdfEmbeds` are upgraded on read, and the next write drops those fields
- Each accepted batch rewrites the whole canvas, because rename, sharing, references and the file viewer read the stored snapshot
- Each accepted batch rewrites the canvas's reference metadata, which delete cleanup relies on; recorded `hosts` must be kept because they cannot be derived from content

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
