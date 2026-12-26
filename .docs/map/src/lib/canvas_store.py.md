# `src/lib/canvas_store.py`

Saves edits to drawing canvases so that several devices can work on the same canvas at once.

Devices send small batches of changes (strokes, frames, attachments, text boxes) instead of the whole canvas. Each accepted batch becomes a numbered revision in a log, is applied to the stored canvas in the same transaction, and wakes the other devices, which replay the log from the revision they have.

Consumes:
- The canvas file in the `documents` table and the log in `canvas_mutations`
- The shared codec of stored JSON documents, for reading and writing the canvas
- The per-user change log, whose broker wakes the canvas streams

Provides:
- The current canvas together with the revision that produced it
- All batches after a given revision, in order, or None when the log no longer holds them all
- Safe retries while the log row exists: a mutation sent again is not applied twice; a batch of repetitions alone is answered with the latest revision they landed at
- For a rename that rewrote a stored canvas itself: the changed entities logged as the next revision, none when no entity changed
- Removal, with each accepted batch, of that canvas's log rows older than the retention

Invariants:
- The lock on the document row serializes all writers of a canvas; whoever logs a rewrite must hold it
- The log entries, the stored canvas and the change-log row commit together
- Revisions are consecutive and the newest one's rows are never removed: the next revision and the gap check of replay depend on it
- Rows logged before the retention existed (`is_prunable` false) are never removed
- Every entity has an id unique within its collection
- A stored canvas that is not valid version 1 JSON is refused, so no batch overwrites it; an empty document counts as an empty canvas
- Top-level fields this version does not know survive a write

Facts:
- Since old rows before the retention stay and newer ones go, the log can have a gap in its middle: a lowest kept revision says nothing about completeness
- A mutation resent after its row was removed is applied again
- Ids missing from older canvases are derived from content and position with stdlib `json` text; another serializer would change the ids
- Older canvases with `pages`, `imageEmbeds` and `pdfEmbeds` are upgraded on read, and the next write drops those fields
- Each accepted batch rewrites the whole canvas and its reference metadata, which delete cleanup relies on; recorded `hosts` must be kept

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/json_io.py`](json_io.py.md)
- [`src/lib/references.py`](references.py.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/canvases.py`](../backend/routes/canvases.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/schemas.py`](../backend/routes/schemas.py.md)
- [`src/backend/routes/share_links.py`](../backend/routes/share_links.py.md)
- [`src/lib/project_rename.py`](project_rename.py.md)
- [`src/lib/share_links.py`](share_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasMutationStore`](#interface-CanvasMutationStore) | class | ×3 | ×9 | Serialize one user's canvas mutations and materialize them atomically. | `src/lib/canvas_store.py:274-361` |
| [`InvalidCanvasSnapshot`](#interface-InvalidCanvasSnapshot) | class | ×3 | ×3 | A stored canvas cannot be safely materialized as a mutation target. | `src/lib/canvas_store.py:57-58` |
| [`is_canvas_key`](#interface-is_canvas_key) | function | ×3 | ×7 |  | `src/lib/canvas_store.py:110-111` |
| [`CanvasBatch`](#interface-CanvasBatch) | class | ×2 | ×5 |  | `src/lib/canvas_store.py:86-96` |
| [`canonical_snapshot`](#interface-canonical_snapshot) | function | ×2 | ×2 | Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else. | `src/lib/canvas_store.py:135-173` |
| [`CanvasMutation`](#interface-CanvasMutation) | class | ×1 | ×1 |  | `src/lib/canvas_store.py:66-82` |
| [`CanvasNotFound`](#interface-CanvasNotFound) | class | ×1 | ×1 | The authenticated user does not own the requested canvas snapshot. | `src/lib/canvas_store.py:53-54` |
| [`Entity`](#interface-Entity) | constant | ×1 | ×1 |  | `src/lib/canvas_store.py:37` |
| [`InvalidCanvasMutation`](#interface-InvalidCanvasMutation) | class | ×1 | ×1 | A mutation would violate the canvas's ID-keyed entity invariant. | `src/lib/canvas_store.py:61-62` |
| [`MutationKind`](#interface-MutationKind) | constant | ×1 | ×1 |  | `src/lib/canvas_store.py:38` |
| [`log_rewrite`](#interface-log_rewrite) | function | ×1 | ×2 | Log the entities a rewrite of the stored snapshot from *before* to *after* changed as one new revision. | `src/lib/canvas_store.py:253-271` |
| [`normalize_canvas_key`](#interface-normalize_canvas_key) | function | ×1 | ×1 | Return a logical canvas key, rejecting paths outside document storage. | `src/lib/canvas_store.py:99-107` |
| [`with_packed_points`](#interface-with_packed_points) | function | ×1 | ×1 | A copy of the canonical *document* for the wire whose strokes hold `packedPoints` in place of `points`. | `src/lib/canvas_store.py:382-393` |
| [`CanvasError`](#interface-CanvasError) | class | ×0 | ×0 | Base error for the canvas mutation module. | `src/lib/canvas_store.py:49-50` |
| [`LOG_RETENTION`](#interface-LOG_RETENTION) | constant | ×0 | ×0 |  | `src/lib/canvas_store.py:35` |

<a id="interface-CanvasMutationStore"></a>

**`CanvasMutationStore`** · `src/lib/canvas_store.py:274-361` · class · ×3 files · ×9 uses

```python
class CanvasMutationStore
```

Serialize one user's canvas mutations and materialize them atomically.

<a id="interface-InvalidCanvasSnapshot"></a>

**`InvalidCanvasSnapshot`** · `src/lib/canvas_store.py:57-58` · class · ×3 files · ×3 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

A stored canvas cannot be safely materialized as a mutation target.

<a id="interface-is_canvas_key"></a>

**`is_canvas_key`** · `src/lib/canvas_store.py:110-111` · function · ×3 files · ×7 uses

```python
def is_canvas_key(key: str) -> bool
```

<a id="interface-CanvasBatch"></a>

**`CanvasBatch`** · `src/lib/canvas_store.py:86-96` · class · ×2 files · ×5 uses

```python
class CanvasBatch
```

<a id="interface-canonical_snapshot"></a>

**`canonical_snapshot`** · `src/lib/canvas_store.py:135-173` · function · ×2 files · ×2 uses

```python
def canonical_snapshot(content: bytes) -> dict[str, Any]
```

Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else.

Top-level fields this version does not know stay, so a write never loses what a newer version stored.

<a id="interface-CanvasMutation"></a>

**`CanvasMutation`** · `src/lib/canvas_store.py:66-82` · class · ×1 files · ×1 uses

```python
class CanvasMutation
```

<a id="interface-CanvasNotFound"></a>

**`CanvasNotFound`** · `src/lib/canvas_store.py:53-54` · class · ×1 files · ×1 uses

```python
class CanvasNotFound(CanvasError)
```

The authenticated user does not own the requested canvas snapshot.

<a id="interface-Entity"></a>

**`Entity`** · `src/lib/canvas_store.py:37` · constant · ×1 files · ×1 uses

```python
Entity
```

<a id="interface-InvalidCanvasMutation"></a>

**`InvalidCanvasMutation`** · `src/lib/canvas_store.py:61-62` · class · ×1 files · ×1 uses

```python
class InvalidCanvasMutation(CanvasError)
```

A mutation would violate the canvas's ID-keyed entity invariant.

<a id="interface-MutationKind"></a>

**`MutationKind`** · `src/lib/canvas_store.py:38` · constant · ×1 files · ×1 uses

```python
MutationKind
```

<a id="interface-log_rewrite"></a>

**`log_rewrite`** · `src/lib/canvas_store.py:253-271` · function · ×1 files · ×2 uses

```python
def log_rewrite(connection: Connection, user_id: UUID, canvas_key: str, before: bytes, after: bytes) -> None
```

Log the entities a rewrite of the stored snapshot from *before* to *after* changed as one new revision.

- The rewrite keeps every entity's place and canonical ID; the caller holds the document row's lock and records the change
- A snapshot no client can open (`InvalidCanvasSnapshot`) gets no revision, nor does a rewrite that changed no entity

<a id="interface-normalize_canvas_key"></a>

**`normalize_canvas_key`** · `src/lib/canvas_store.py:99-107` · function · ×1 files · ×1 uses

```python
def normalize_canvas_key(canvas_key: str) -> str
```

Return a logical canvas key, rejecting paths outside document storage.

<a id="interface-with_packed_points"></a>

**`with_packed_points`** · `src/lib/canvas_store.py:382-393` · function · ×1 files · ×1 uses

```python
def with_packed_points(document: dict[str, Any]) -> dict[str, Any]
```

A copy of the canonical *document* for the wire whose strokes hold `packedPoints` in place of `points`.

- x and y count in hundredths and pressure in thousandths, the precision ink is stored in, as steps from the point before
- A stroke with finer points, drawn before ink was rounded, keeps `points`: nothing is lost on the way

<a id="interface-CanvasError"></a>

**`CanvasError`** · `src/lib/canvas_store.py:49-50` · class · ×0 files · ×0 uses

```python
class CanvasError(RuntimeError)
```

Base error for the canvas mutation module.

<a id="interface-LOG_RETENTION"></a>

**`LOG_RETENTION`** · `src/lib/canvas_store.py:35` · constant · ×0 files · ×0 uses

```python
LOG_RETENTION
```
