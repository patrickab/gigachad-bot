# `src/lib/content/references.py`

Deletes derived data such as library PDFs, annotation canvases and uploads once no stored item uses them.

Consumes:
- Reference metadata stored beside chats, projects and canvases
- Workbench links, to drop those of a removed document folder

Provides:
- The release step every delete runs after its commit
- A dry run listing what earlier deletes left behind

Invariants:
- While a stored chat is unreadable, an upload it could show is kept
- MinerU output is never deleted

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/content/chat_store.py`](chat_store.py.md)
- [`src/lib/content/sandbox_store.py`](sandbox_store.py.md)
- [`src/lib/content/workbench.py`](workbench.py.md)
- [`src/lib/content/workbench_links.py`](workbench_links.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)
- [`src/lib/storage/changes.py`](../storage/changes.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/db_schema.py`](../storage/db_schema.py.md)
- [`src/lib/storage/json_docs.py`](../storage/json_docs.py.md)
- [`src/lib/storage/postgres_data_store.py`](../storage/postgres_data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../../backend/routes/file_attach.py.md)
- [`src/backend/routes/files.py`](../../backend/routes/files.py.md)
- [`src/backend/routes/fileviewer.py`](../../backend/routes/fileviewer.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/assistant/chat_cleanup.py`](../assistant/chat_cleanup.py.md)
- [`src/lib/content/canvas_store.py`](canvas_store.py.md)
- [`src/lib/content/chat_store.py`](chat_store.py.md)
- [`src/lib/content/document_service.py`](document_service.py.md)
- [`src/lib/content/project_store.py`](project_store.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`References`](#interface-References) | class | ×5 | ×8 | One user's references, and the release of derived data nothing uses any more. | `src/lib/content/references.py:299-510` |
| [`Released`](#interface-Released) | class | ×5 | ×17 | What a delete let go of, cleaned up by `References.release` once the delete committed. | `src/lib/content/references.py:185-205` |
| [`is_project_document`](#interface-is_project_document) | function | ×3 | ×4 |  | `src/lib/content/references.py:157-159` |
| [`canvas_meta`](#interface-canvas_meta) | function | ×2 | ×2 | The meta stored beside a canvas: its references. | `src/lib/content/references.py:105-107` |
| [`annotation_canvas`](#interface-annotation_canvas) | function | ×1 | ×1 | The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with… | `src/lib/content/references.py:167-181` |
| [`canvas_refs`](#interface-canvas_refs) | function | ×0 | ×0 | Paths the frames and attachments of a parsed canvas point at, nested inline canvases included. | `src/lib/content/references.py:86-102` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/content/references.py:70` |
| [`main`](#interface-main) | function | ×0 | ×0 | Print, per user, the derived data and uploads no stored item uses any more, with their sizes. | `src/lib/content/references.py:523-540` |

<a id="interface-References"></a>

**`References`** · `src/lib/content/references.py:299-510` · class · ×5 files · ×8 uses

```python
class References
```

One user's references, and the release of derived data nothing uses any more.

<a id="interface-Released"></a>

**`Released`** · `src/lib/content/references.py:185-205` · class · ×5 files · ×17 uses

```python
class Released
```

What a delete let go of, cleaned up by `References.release` once the delete committed.

- `owned` keys are the deleted item's own data and go, except an upload another chat shows
- `refs` go only once nothing uses them
- `chats` are deleted chats `(chat_id, project slug)`, whose uploads go unless a stored chat shows them
- `uploads` are what the deleted chats showed (`upload_id`), gone once no chat shows them and their own chat is gone too
- `sandbox_assets` are the SHA-256 of the sandbox files the deleted chats showed, released by `ChatCleanup`

<a id="interface-is_project_document"></a>

**`is_project_document`** · `src/lib/content/references.py:157-159` · function · ×3 files · ×4 uses

```python
def is_project_document(key: str) -> bool
```

<a id="interface-canvas_meta"></a>

**`canvas_meta`** · `src/lib/content/references.py:105-107` · function · ×2 files · ×2 uses

```python
def canvas_meta(document: object) -> Meta
```

The meta stored beside a canvas: its references.

<a id="interface-annotation_canvas"></a>

**`annotation_canvas`** · `src/lib/content/references.py:167-181` · function · ×1 files · ×1 uses

```python
def annotation_canvas(docs: DataStore, sha256: str, host: str | None = None) -> str
```

The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with it.

<a id="interface-canvas_refs"></a>

**`canvas_refs`** · `src/lib/content/references.py:86-102` · function · ×0 files · ×0 uses

```python
def canvas_refs(document: object) -> list[str]
```

Paths the frames and attachments of a parsed canvas point at, nested inline canvases included.

<a id="interface-log"></a>

**`log`** · `src/lib/content/references.py:70` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-main"></a>

**`main`** · `src/lib/content/references.py:523-540` · function · ×0 files · ×0 uses

```python
def main() -> None
```

Print, per user, the derived data and uploads no stored item uses any more, with their sizes.
