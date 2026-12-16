# `src/lib/references.py`

What stored items reference, and the cleanup every delete runs to drop derived data nothing references any more.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/asset_store.py`](asset_store.py.md)
- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/chat_store.py`](chat_store.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/db_schema.py`](db_schema.py.md)
- [`src/lib/json_docs.py`](json_docs.py.md)
- [`src/lib/postgres_data_store.py`](postgres_data_store.py.md)
- [`src/lib/sandbox_store.py`](sandbox_store.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)
- [`src/lib/workbench/__init__.py`](workbench/__init__.py.md)
- [`src/lib/workbench/links.py`](workbench/links.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/files.py`](../backend/routes/files.py.md)
- [`src/backend/routes/fileviewer.py`](../backend/routes/fileviewer.py.md)
- [`src/lib/canvas_store.py`](canvas_store.py.md)
- [`src/lib/chat_cleanup.py`](chat_cleanup.py.md)
- [`src/lib/chat_store.py`](chat_store.py.md)
- [`src/lib/document_service.py`](document_service.py.md)
- [`src/lib/project_store.py`](project_store.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`References`](#interface-References) | class | ×5 | ×8 | One user's references, and the release of derived data nothing uses any more. | `src/lib/references.py:247-452` |
| [`Released`](#interface-Released) | class | ×5 | ×15 | What a delete let go of, cleaned up by `References.release` once the delete committed. | `src/lib/references.py:172-186` |
| [`annotation_canvas`](#interface-annotation_canvas) | function | ×1 | ×1 | The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with… | `src/lib/references.py:154-168` |
| [`canvas_meta`](#interface-canvas_meta) | function | ×1 | ×1 | The meta stored beside a canvas: its references. | `src/lib/references.py:92-94` |
| [`is_project_document`](#interface-is_project_document) | function | ×1 | ×2 |  | `src/lib/references.py:144-146` |
| [`canvas_refs`](#interface-canvas_refs) | function | ×0 | ×0 | Paths the frames and attachments of a parsed canvas point at, nested inline canvases included. | `src/lib/references.py:73-89` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/references.py:65` |
| [`main`](#interface-main) | function | ×0 | ×0 | Print, per user, the derived data and uploads no stored item uses any more, with their sizes. | `src/lib/references.py:469-486` |

<a id="interface-References"></a>

**`References`** · `src/lib/references.py:247-452` · class · ×5 files · ×8 uses

```python
class References
```

One user's references, and the release of derived data nothing uses any more.

<a id="interface-Released"></a>

**`Released`** · `src/lib/references.py:172-186` · class · ×5 files · ×15 uses

```python
class Released
```

What a delete let go of, cleaned up by `References.release` once the delete committed.

`owned` keys are the deleted item's own data and always go, `refs` only once nothing uses them,
`chats` are deleted chats `(chat_id, project slug)` whose uploads go with them.

<a id="interface-annotation_canvas"></a>

**`annotation_canvas`** · `src/lib/references.py:154-168` · function · ×1 files · ×1 uses

```python
def annotation_canvas(docs: DataStore, sha256: str, host: str | None = None) -> str
```

The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with it.

<a id="interface-canvas_meta"></a>

**`canvas_meta`** · `src/lib/references.py:92-94` · function · ×1 files · ×1 uses

```python
def canvas_meta(document: object) -> Meta
```

The meta stored beside a canvas: its references.

<a id="interface-is_project_document"></a>

**`is_project_document`** · `src/lib/references.py:144-146` · function · ×1 files · ×2 uses

```python
def is_project_document(key: str) -> bool
```

<a id="interface-canvas_refs"></a>

**`canvas_refs`** · `src/lib/references.py:73-89` · function · ×0 files · ×0 uses

```python
def canvas_refs(document: object) -> list[str]
```

Paths the frames and attachments of a parsed canvas point at, nested inline canvases included.

<a id="interface-log"></a>

**`log`** · `src/lib/references.py:65` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-main"></a>

**`main`** · `src/lib/references.py:469-486` · function · ×0 files · ×0 uses

```python
def main() -> None
```

Print, per user, the derived data and uploads no stored item uses any more, with their sizes.
