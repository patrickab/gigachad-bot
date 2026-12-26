# `src/lib/storage/json_docs.py`

Reads and writes JSON documents by storage key, with metadata kept beside them.

Consumes:
- The storage interface and the stored JSON format

Provides:
- Reading one or many parsed documents with a fallback, listing metadata, and writing

Facts:
- Metadata that is missing or lacks a required field is derived from the content on read and stored back

## Directory

- [`src/lib/storage/`](../storage.md)

## Imports

- [`src/lib/foundation/json_io.py`](../foundation/json_io.py.md)
- [`src/lib/storage/data_store.py`](data_store.py.md)

## Imported by

- [`src/lib/content/chat_store.py`](../content/chat_store.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)
- [`src/lib/content/sandbox_store.py`](../content/sandbox_store.py.md)
- [`src/lib/content/workbench_links.py`](../content/workbench_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`JsonDocs`](#interface-JsonDocs) | class | ×4 | ×7 | Read and write JSON values by storage key. | `src/lib/storage/json_docs.py:17-102` |
| [`JsonValue`](#interface-JsonValue) | constant | ×0 | ×0 |  | `src/lib/storage/json_docs.py:14` |

<a id="interface-JsonDocs"></a>

**`JsonDocs`** · `src/lib/storage/json_docs.py:17-102` · class · ×4 files · ×7 uses

```python
class JsonDocs
```

Read and write JSON values by storage key.

<a id="interface-JsonValue"></a>

**`JsonValue`** · `src/lib/storage/json_docs.py:14` · constant · ×0 files · ×0 uses

```python
JsonValue
```
