# `src/lib/json_io.py`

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

- [`src/lib/`](../lib.md)

## Imported by

- [`src/lib/json_docs.py`](json_docs.py.md)
- [`src/lib/project_rename.py`](project_rename.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`dump_json`](#interface-dump_json) | function | ×2 | ×5 | Serialize *data* in the stored format: 2-space indent, unescaped unicode, trailing newline. | `src/lib/json_io.py:7-9` |

<a id="interface-dump_json"></a>

**`dump_json`** · `src/lib/json_io.py:7-9` · function · ×2 files · ×5 uses

```python
def dump_json(data: dict[str, Any] | list[Any]) -> str
```

Serialize *data* in the stored format: 2-space indent, unescaped unicode, trailing newline.
