# `src/lib/foundation/json_io.py`

Defines how the app writes and parses its stored JSON documents.

Large chats and canvases are saved often, so a fast parser (orjson) does the work and does not hold up the server. What it refuses goes through Python's own JSON module.

Consumes:
- orjson, for speed on documents of many megabytes

Provides:
- Compact JSON bytes: no indent, no trailing newline, unescaped unicode, key order kept
- Reading of every stored document, including older ones with indent
- A ValueError for malformed content and for text that cannot be encoded

Invariants:
- What orjson refuses must fall back to the standard module, otherwise a chat save fails or a stored document reads as missing

Facts:
- NaN is written as null, except in a document that needs the fallback: there it is written as NaN
- Integers beyond 64 bit are written exactly but read back as floats
- Changing the format changes the bytes, and so the content hash, of every document written afterwards

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../../scripts/compact_stored_data.py.md)
- [`src/lib/content/canvas_store.py`](../content/canvas_store.py.md)
- [`src/lib/content/project_rename.py`](../content/project_rename.py.md)
- [`src/lib/storage/json_docs.py`](../storage/json_docs.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`dump_json`](#interface-dump_json) | function | ×4 | ×8 | Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded. | `src/lib/foundation/json_io.py:21-27` |
| [`load_json`](#interface-load_json) | function | ×4 | ×8 | Parse a stored document. ValueError when it is malformed. | `src/lib/foundation/json_io.py:12-18` |

<a id="interface-dump_json"></a>

**`dump_json`** · `src/lib/foundation/json_io.py:21-27` · function · ×4 files · ×8 uses

```python
def dump_json(data: dict[str, Any] | list[Any]) -> bytes
```

Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded.

<a id="interface-load_json"></a>

**`load_json`** · `src/lib/foundation/json_io.py:12-18` · function · ×4 files · ×8 uses

```python
def load_json(content: bytes) -> Any
```

Parse a stored document. ValueError when it is malformed.
