# `src/lib/json_io.py`

The stored JSON byte format, shared by ``JsonDocs`` and atomic multi-document writes.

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
