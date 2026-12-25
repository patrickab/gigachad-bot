# `src/lib/json_docs.py`

Reads and writes JSON documents in the app's data store, with revisions and small listing metadata.

The data store holds raw bytes by key. This layer gives the rest of the backend one JSON format, one rule for missing or broken documents, and summaries for listings that spare reading every document.

Consumes:
- A data store with revisions, batch reads, per-key metadata and multi-key transactions

Provides:
- Tolerant reads with a fallback value, and a strict read that returns the revision
- Writes guarded by an expected revision when the caller gives one, else the last writer wins, and atomic writes and deletes of several documents
- Listing metadata that is computed and stored when missing or outdated

Invariants:
- Every write uses the shared stored JSON format

Facts:
- Tolerant reads treat a malformed document like a missing one; use the strict read before overwriting based on content
- Listing metadata can write: missing entries are derived from the documents and stored back with the hash of the content read
- The multi-document write is atomic; only documents given an expected revision are guarded, written and deleted ones alike, for the others the last writer wins
- An expected revision of a document that is neither written nor deleted is ignored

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
| [`JsonDocs`](#interface-JsonDocs) | class | ×4 | ×7 | Read and write JSON values by storage key. | `src/lib/json_docs.py:17-102` |
| [`JsonValue`](#interface-JsonValue) | constant | ×0 | ×0 |  | `src/lib/json_docs.py:14` |

<a id="interface-JsonDocs"></a>

**`JsonDocs`** · `src/lib/json_docs.py:17-102` · class · ×4 files · ×7 uses

```python
class JsonDocs
```

Read and write JSON values by storage key.

<a id="interface-JsonValue"></a>

**`JsonValue`** · `src/lib/json_docs.py:14` · constant · ×0 files · ×0 uses

```python
JsonValue
```
