# `src/lib/content/canvas_store.py`

Stores drawing canvases that several pages edit at once and keeps the change log others catch up from.

A page sends mutations (upsert or delete of a stroke, frame, attachment or text note), which become numbered revisions of the canvas document. Other pages replay the revisions they missed, or load the whole canvas when the log no longer holds them.

Consumes:
- PostgreSQL tables `documents` and `canvas_mutations`, through the user's scope
- The change record of the user scope, which announces a canvas write

Provides:
- Snapshot with revision, replay since a revision (None when the log is incomplete) and idempotent apply of mutations
- A mutation id already in the log is not applied again; a mutation sent again after it was pruned (30 days) counts as new
- `log_rewrite` logs entities changed by a rewrite of the stored content as one revision
- A packed form of stroke points that makes a canvas smaller to send

Invariants:
- Revisions of a canvas are consecutive and pruning never removes the newest one: `replay` detects missing history by that
- A revision is reserved only while the canvas's document row is locked `FOR UPDATE`
- `log_rewrite` needs both contents to hold the same entities in the same order, and a caller that holds the row lock and records the change

Facts:
- Entities without an id get a deterministic one from their position and content; changing that formula renames the entities of old canvases between reads
- Unknown top-level fields are kept, so a write does not drop what a newer version stored; a viewport that is no object is dropped
- The earliest canvas format is refused rather than read, since reading it would lose its old lists
- `meta.hosts` is carried over on write because it does not follow from the content
- A canvas key is a storage key ending in `.canvas`
- A stroke with finer precision than hundredths (x, y) or thousandths (pressure) keeps `points` instead of `packedPoints`

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/content/references.py`](references.py.md)
- [`src/lib/foundation/json_io.py`](../foundation/json_io.py.md)
- [`src/lib/storage/changes.py`](../storage/changes.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)

## Imported by

- [`src/backend/routes/canvases.py`](../../backend/routes/canvases.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/schemas.py`](../../backend/routes/schemas.py.md)
- [`src/backend/routes/share_links.py`](../../backend/routes/share_links.py.md)
- [`src/lib/content/project_rename.py`](project_rename.py.md)
- [`src/lib/content/share_links.py`](share_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasMutationStore`](#interface-CanvasMutationStore) | class | ×3 | ×9 | One user's canvases. | `src/lib/content/canvas_store.py:267-351` |
| [`CanvasBatch`](#interface-CanvasBatch) | class | ×2 | ×5 |  | `src/lib/content/canvas_store.py:79-89` |
| [`InvalidCanvasSnapshot`](#interface-InvalidCanvasSnapshot) | class | ×2 | ×2 | The stored content is not a canvas this version can read. | `src/lib/content/canvas_store.py:50-51` |
| [`is_canvas_key`](#interface-is_canvas_key) | function | ×2 | ×4 |  | `src/lib/content/canvas_store.py:103-104` |
| [`CanvasMutation`](#interface-CanvasMutation) | class | ×1 | ×1 |  | `src/lib/content/canvas_store.py:59-75` |
| [`CanvasNotFound`](#interface-CanvasNotFound) | class | ×1 | ×1 | The user has no canvas under this key. | `src/lib/content/canvas_store.py:46-47` |
| [`Entity`](#interface-Entity) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:27` |
| [`InvalidCanvasMutation`](#interface-InvalidCanvasMutation) | class | ×1 | ×1 | A mutation whose id and value do not fit its kind. | `src/lib/content/canvas_store.py:54-55` |
| [`MutationKind`](#interface-MutationKind) | constant | ×1 | ×1 |  | `src/lib/content/canvas_store.py:28` |
| [`canonical_snapshot`](#interface-canonical_snapshot) | function | ×1 | ×1 | The canvas in *content*, every entity with an id and every note with a size; blank content is an empty canvas. | `src/lib/content/canvas_store.py:137-168` |
| [`log_rewrite`](#interface-log_rewrite) | function | ×1 | ×2 | Log the entities that differ between the stored contents *before* and *after* as one revision, if any do. | `src/lib/content/canvas_store.py:245-264` |
| [`normalize_canvas_key`](#interface-normalize_canvas_key) | function | ×1 | ×1 | The canonical form of *canvas_key*; raises `CanvasNotFound` for a key that cannot name a canvas. | `src/lib/content/canvas_store.py:92-100` |
| [`with_packed_points`](#interface-with_packed_points) | function | ×1 | ×1 | A smaller copy of *document* whose strokes hold `packedPoints` in place of `points`. | `src/lib/content/canvas_store.py:372-383` |
| [`CanvasError`](#interface-CanvasError) | class | ×0 | ×0 |  | `src/lib/content/canvas_store.py:42-43` |
| [`LOG_RETENTION`](#interface-LOG_RETENTION) | constant | ×0 | ×0 |  | `src/lib/content/canvas_store.py:25` |

<a id="interface-CanvasMutationStore"></a>

**`CanvasMutationStore`** · `src/lib/content/canvas_store.py:267-351` · class · ×3 files · ×9 uses

```python
class CanvasMutationStore
```

One user's canvases.

<a id="interface-CanvasBatch"></a>

**`CanvasBatch`** · `src/lib/content/canvas_store.py:79-89` · class · ×2 files · ×5 uses

```python
class CanvasBatch
```

<a id="interface-InvalidCanvasSnapshot"></a>

**`InvalidCanvasSnapshot`** · `src/lib/content/canvas_store.py:50-51` · class · ×2 files · ×2 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

The stored content is not a canvas this version can read.

<a id="interface-is_canvas_key"></a>

**`is_canvas_key`** · `src/lib/content/canvas_store.py:103-104` · function · ×2 files · ×4 uses

```python
def is_canvas_key(key: str) -> bool
```

<a id="interface-CanvasMutation"></a>

**`CanvasMutation`** · `src/lib/content/canvas_store.py:59-75` · class · ×1 files · ×1 uses

```python
class CanvasMutation
```

<a id="interface-CanvasNotFound"></a>

**`CanvasNotFound`** · `src/lib/content/canvas_store.py:46-47` · class · ×1 files · ×1 uses

```python
class CanvasNotFound(CanvasError)
```

The user has no canvas under this key.

<a id="interface-Entity"></a>

**`Entity`** · `src/lib/content/canvas_store.py:27` · constant · ×1 files · ×1 uses

```python
Entity
```

<a id="interface-InvalidCanvasMutation"></a>

**`InvalidCanvasMutation`** · `src/lib/content/canvas_store.py:54-55` · class · ×1 files · ×1 uses

```python
class InvalidCanvasMutation(CanvasError)
```

A mutation whose id and value do not fit its kind.

<a id="interface-MutationKind"></a>

**`MutationKind`** · `src/lib/content/canvas_store.py:28` · constant · ×1 files · ×1 uses

```python
MutationKind
```

<a id="interface-canonical_snapshot"></a>

**`canonical_snapshot`** · `src/lib/content/canvas_store.py:137-168` · function · ×1 files · ×1 uses

```python
def canonical_snapshot(content: bytes) -> dict[str, Any]
```

The canvas in *content*, every entity with an id and every note with a size; blank content is an empty canvas.

- Unknown top-level fields stay, so a write does not lose what a newer version stored
- A canvas of the earliest shape is refused, since reading it without its old lists would lose them

<a id="interface-log_rewrite"></a>

**`log_rewrite`** · `src/lib/content/canvas_store.py:245-264` · function · ×1 files · ×2 uses

```python
def log_rewrite(connection: Connection, user_id: UUID, canvas_key: str, before: bytes, after: bytes) -> None
```

Log the entities that differ between the stored contents *before* and *after* as one revision, if any do.

- Both hold the same entities in the same order
- The caller holds the lock on the document row and records the change
- Content that is no readable canvas is skipped

<a id="interface-normalize_canvas_key"></a>

**`normalize_canvas_key`** · `src/lib/content/canvas_store.py:92-100` · function · ×1 files · ×1 uses

```python
def normalize_canvas_key(canvas_key: str) -> str
```

The canonical form of *canvas_key*; raises `CanvasNotFound` for a key that cannot name a canvas.

<a id="interface-with_packed_points"></a>

**`with_packed_points`** · `src/lib/content/canvas_store.py:372-383` · function · ×1 files · ×1 uses

```python
def with_packed_points(document: dict[str, Any]) -> dict[str, Any]
```

A smaller copy of *document* whose strokes hold `packedPoints` in place of `points`.

- `packedPoints` is flat: x and y in hundredths, pressure in thousandths, each as the step from the point before
- A stroke with finer points than that keeps `points`

<a id="interface-CanvasError"></a>

**`CanvasError`** · `src/lib/content/canvas_store.py:42-43` · class · ×0 files · ×0 uses

```python
class CanvasError(RuntimeError)
```

<a id="interface-LOG_RETENTION"></a>

**`LOG_RETENTION`** · `src/lib/content/canvas_store.py:25` · constant · ×0 files · ×0 uses

```python
LOG_RETENTION
```
