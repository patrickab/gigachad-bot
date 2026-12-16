# `src/lib/json_docs.py`

JSON documents over a ``DataStore``: one reader with a fallback, one writer in the stored byte format.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/json_io.py`](json_io.py.md)

## Imported by

- [`src/lib/chat_store.py`](chat_store.py.md)
- [`src/lib/references.py`](references.py.md)
- [`src/lib/sandbox_store.py`](sandbox_store.py.md)
- [`src/lib/workbench/links.py`](workbench/links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`JsonDocs`](#interface-JsonDocs) | class | ×4 | ×7 | Read and write JSON values by storage key. | `src/lib/json_docs.py:18-92` |
| [`JsonValue`](#interface-JsonValue) | constant | ×0 | ×0 |  | `src/lib/json_docs.py:15` |

<a id="interface-JsonDocs"></a>

**`JsonDocs`** · `src/lib/json_docs.py:18-92` · class · ×4 files · ×7 uses

```python
class JsonDocs
```

Read and write JSON values by storage key.

<a id="interface-JsonValue"></a>

**`JsonValue`** · `src/lib/json_docs.py:15` · constant · ×0 files · ×0 uses

```python
JsonValue
```
