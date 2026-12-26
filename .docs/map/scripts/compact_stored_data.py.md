# `scripts/compact_stored_data.py`

Shrinks what older versions stored: `compact_stored_data.py [--apply --backup <fresh dump>]`, once per database.

## Directory

- [`scripts/`](../scripts.md)

## Imports

- [`src/lib/assistant/sandbox_service.py`](../src/lib/assistant/sandbox_service.py.md)
- [`src/lib/content/canvas_store.py`](../src/lib/content/canvas_store.py.md)
- [`src/lib/content/chat_store.py`](../src/lib/content/chat_store.py.md)
- [`src/lib/content/references.py`](../src/lib/content/references.py.md)
- [`src/lib/foundation/json_io.py`](../src/lib/foundation/json_io.py.md)
- [`src/lib/storage/asset_store.py`](../src/lib/storage/asset_store.py.md)
- [`src/lib/storage/changes.py`](../src/lib/storage/changes.py.md)
- [`src/lib/storage/data_store.py`](../src/lib/storage/data_store.py.md)
- [`src/lib/storage/db_schema.py`](../src/lib/storage/db_schema.py.md)
- [`src/lib/storage/storage_namespace.py`](../src/lib/storage/storage_namespace.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`compact`](#interface-compact) | function | ×0 | ×0 | Documents, bytes before and bytes after of what was, or would be, compacted, for canvases and chats. | `scripts/compact_stored_data.py:134-149` |
| [`compact_canvas`](#interface-compact_canvas) | function | ×0 | ×0 | The canvas with its ink rounded, None when nothing changes or no version of the app opens it. | `scripts/compact_stored_data.py:53-69` |
| [`compact_chat`](#interface-compact_chat) | function | ×0 | ×0 | The chat naming its figures by sandbox file, with each file's content by key. None when it holds no figure. | `scripts/compact_stored_data.py:72-89` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `scripts/compact_stored_data.py:152-166` |

<a id="interface-compact"></a>

**`compact`** · `scripts/compact_stored_data.py:134-149` · function · ×0 files · ×0 uses

```python
def compact(pool: ConnectionPool, *, apply: bool) -> dict[str, tuple[int, int, int]]
```

Documents, bytes before and bytes after of what was, or would be, compacted, for canvases and chats.

<a id="interface-compact_canvas"></a>

**`compact_canvas`** · `scripts/compact_stored_data.py:53-69` · function · ×0 files · ×0 uses

```python
def compact_canvas(content: bytes) -> dict[str, Any] | None
```

The canvas with its ink rounded, None when nothing changes or no version of the app opens it.

`canonical_snapshot` names strokes without an id by a hash of their exact points, so it runs before the rounding and
its ids are stored: open windows go on naming the same strokes.

<a id="interface-compact_chat"></a>

**`compact_chat`** · `scripts/compact_stored_data.py:72-89` · function · ×0 files · ×0 uses

```python
def compact_chat(content: bytes) -> tuple[dict[str, Any], dict[str, bytes]] | None
```

The chat naming its figures by sandbox file, with each file's content by key. None when it holds no figure.

<a id="interface-main"></a>

**`main`** · `scripts/compact_stored_data.py:152-166` · function · ×0 files · ×0 uses

```python
def main() -> None
```
