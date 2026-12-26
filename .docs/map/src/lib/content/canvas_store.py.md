# `src/lib/content/canvas_store.py`

Transactional authority for collaborative ``.canvas`` mutation batches.

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/content/references.py`](references.py.md)
- [`src/lib/foundation/json_io.py`](../foundation/json_io.py.md)
- [`src/lib/storage/changes.py`](../storage/changes.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/canvases.py`](../../backend/routes/canvases.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/schemas.py`](../../backend/routes/schemas.py.md)
- [`src/backend/routes/share_links.py`](../../backend/routes/share_links.py.md)
- [`src/lib/content/project_rename.py`](project_rename.py.md)
- [`src/lib/content/share_links.py`](share_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasMutationStore`](#interface-CanvasMutationStore) | class | ×3 | ×9 | Serialize one user's canvas mutations and materialize them atomically. | `src/lib/content/canvas_store.py:274-361` |
| [`InvalidCanvasSnapshot`](#interface-InvalidCanvasSnapshot) | class | ×3 | ×3 | A stored canvas cannot be safely materialized as a mutation target. | `src/lib/content/canvas_store.py:57-58` |
| [`is_canvas_key`](#interface-is_canvas_key) | function | ×3 | ×7 |  | `src/lib/content/canvas_store.py:110-111` |
| [`CanvasBatch`](#interface-CanvasBatch) | class | ×2 | ×5 |  | `src/lib/content/canvas_store.py:86-96` |
| [`canonical_snapshot`](#interface-canonical_snapshot) | function | ×2 | ×2 | Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else. | `src/lib/content/canvas_store.py:135-173` |
| [`CanvasMutation`](#interface-CanvasMutation) | class | ×1 | ×1 |  | `src/lib/content/canvas_store.py:66-82` |
| [`CanvasNotFound`](#interface-CanvasNotFound) | class | ×1 | ×1 | The authenticated user does not own the requested canvas snapshot. | `src/lib/content/canvas_store.py:53-54` |
| [`Entity`](#interface-Entity) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:37` |
| [`InvalidCanvasMutation`](#interface-InvalidCanvasMutation) | class | ×1 | ×1 | A mutation would violate the canvas's ID-keyed entity invariant. | `src/lib/content/canvas_store.py:61-62` |
| [`MutationKind`](#interface-MutationKind) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:38` |
| [`log_rewrite`](#interface-log_rewrite) | function | ×1 | ×2 | Log the entities a rewrite of the stored snapshot from *before* to *after* changed as one new revision. | `src/lib/content/canvas_store.py:253-271` |
| [`normalize_canvas_key`](#interface-normalize_canvas_key) | function | ×1 | ×1 | Return a logical canvas key, rejecting paths outside document storage. | `src/lib/content/canvas_store.py:99-107` |
| [`with_packed_points`](#interface-with_packed_points) | function | ×1 | ×1 | A copy of the canonical *document* for the wire whose strokes hold `packedPoints` in place of `points`. | `src/lib/content/canvas_store.py:382-393` |
| [`CanvasError`](#interface-CanvasError) | class | ×0 | ×0 | Base error for the canvas mutation module. | `src/lib/content/canvas_store.py:49-50` |
| [`LOG_RETENTION`](#interface-LOG_RETENTION) | constant | ×0 | ×0 |  | `src/lib/content/canvas_store.py:35` |

<a id="interface-CanvasMutationStore"></a>

**`CanvasMutationStore`** · `src/lib/content/canvas_store.py:274-361` · class · ×3 files · ×9 uses

```python
class CanvasMutationStore
```

Serialize one user's canvas mutations and materialize them atomically.

<a id="interface-InvalidCanvasSnapshot"></a>

**`InvalidCanvasSnapshot`** · `src/lib/content/canvas_store.py:57-58` · class · ×3 files · ×3 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

A stored canvas cannot be safely materialized as a mutation target.

<a id="interface-is_canvas_key"></a>

**`is_canvas_key`** · `src/lib/content/canvas_store.py:110-111` · function · ×3 files · ×7 uses

```python
def is_canvas_key(key: str) -> bool
```

<a id="interface-CanvasBatch"></a>

**`CanvasBatch`** · `src/lib/content/canvas_store.py:86-96` · class · ×2 files · ×5 uses

```python
class CanvasBatch
```

<a id="interface-canonical_snapshot"></a>

**`canonical_snapshot`** · `src/lib/content/canvas_store.py:135-173` · function · ×2 files · ×2 uses

```python
def canonical_snapshot(content: bytes) -> dict[str, Any]
```

Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else.

Top-level fields this version does not know stay, so a write never loses what a newer version stored.

<a id="interface-CanvasMutation"></a>

**`CanvasMutation`** · `src/lib/content/canvas_store.py:66-82` · class · ×1 files · ×1 uses

```python
class CanvasMutation
```

<a id="interface-CanvasNotFound"></a>

**`CanvasNotFound`** · `src/lib/content/canvas_store.py:53-54` · class · ×1 files · ×1 uses

```python
class CanvasNotFound(CanvasError)
```

The authenticated user does not own the requested canvas snapshot.

<a id="interface-Entity"></a>

**`Entity`** · `src/lib/content/canvas_store.py:37` · constant · ×1 files · ×1 uses

```python
Entity
```

<a id="interface-InvalidCanvasMutation"></a>

**`InvalidCanvasMutation`** · `src/lib/content/canvas_store.py:61-62` · class · ×1 files · ×1 uses

```python
class InvalidCanvasMutation(CanvasError)
```

A mutation would violate the canvas's ID-keyed entity invariant.

<a id="interface-MutationKind"></a>

**`MutationKind`** · `src/lib/content/canvas_store.py:38` · constant · ×1 files · ×1 uses

```python
MutationKind
```

<a id="interface-log_rewrite"></a>

**`log_rewrite`** · `src/lib/content/canvas_store.py:253-271` · function · ×1 files · ×2 uses

```python
def log_rewrite(connection: Connection, user_id: UUID, canvas_key: str, before: bytes, after: bytes) -> None
```

Log the entities a rewrite of the stored snapshot from *before* to *after* changed as one new revision.

- The rewrite keeps every entity's place and canonical ID; the caller holds the document row's lock and records the change
- A snapshot no client can open (`InvalidCanvasSnapshot`) gets no revision, nor does a rewrite that changed no entity

<a id="interface-normalize_canvas_key"></a>

**`normalize_canvas_key`** · `src/lib/content/canvas_store.py:99-107` · function · ×1 files · ×1 uses

```python
def normalize_canvas_key(canvas_key: str) -> str
```

Return a logical canvas key, rejecting paths outside document storage.

<a id="interface-with_packed_points"></a>

**`with_packed_points`** · `src/lib/content/canvas_store.py:382-393` · function · ×1 files · ×1 uses

```python
def with_packed_points(document: dict[str, Any]) -> dict[str, Any]
```

A copy of the canonical *document* for the wire whose strokes hold `packedPoints` in place of `points`.

- x and y count in hundredths and pressure in thousandths, the precision ink is stored in, as steps from the point before
- A stroke with finer points, drawn before ink was rounded, keeps `points`: nothing is lost on the way

<a id="interface-CanvasError"></a>

**`CanvasError`** · `src/lib/content/canvas_store.py:49-50` · class · ×0 files · ×0 uses

```python
class CanvasError(RuntimeError)
```

Base error for the canvas mutation module.

<a id="interface-LOG_RETENTION"></a>

**`LOG_RETENTION`** · `src/lib/content/canvas_store.py:35` · constant · ×0 files · ×0 uses

```python
LOG_RETENTION
```
