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
- What a canvas of the earliest format points at counts as used, though such a canvas can no longer be opened, else a cleanup would delete it

Facts:
- The chat links of a released document folder are forgotten before the folder is removed, so a refused links file leaves folder and links in place

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/content/chat_store.py`](chat_store.py.md)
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
| [`References`](#interface-References) | class | ×5 | ×8 | One user's references, and the release of derived data nothing uses any more. | `src/lib/content/references.py:272-463` |
| [`Released`](#interface-Released) | class | ×5 | ×17 | What a delete let go of, for `References.release` once the delete committed. | `src/lib/content/references.py:164-183` |
| [`is_project_document`](#interface-is_project_document) | function | ×3 | ×4 |  | `src/lib/content/references.py:136-138` |
| [`UNSUPPORTED_CANVAS_COLLECTIONS`](#interface-UNSUPPORTED_CANVAS_COLLECTIONS) | constant | ×1 | ×1 |  | `src/lib/content/references.py:53` |
| [`annotation_canvas`](#interface-annotation_canvas) | function | ×1 | ×1 | Key of the annotation canvas of the PDF with *sha256*, created on first use. It stays while the file *host* has that… | `src/lib/content/references.py:146-160` |
| [`canvas_meta`](#interface-canvas_meta) | function | ×1 | ×1 | The meta stored beside a canvas. | `src/lib/content/references.py:84-86` |
| [`canvas_refs`](#interface-canvas_refs) | function | ×0 | ×0 | Paths the frames and attachments of a parsed canvas point at, nested inline canvases included. | `src/lib/content/references.py:65-81` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/content/references.py:48` |
| [`main`](#interface-main) | function | ×0 | ×0 | Print, per user, the derived data and uploads no stored item uses any more, with their sizes. | `src/lib/content/references.py:476-492` |

<a id="interface-References"></a>

**`References`** · `src/lib/content/references.py:272-463` · class · ×5 files · ×8 uses

```python
class References
```

One user's references, and the release of derived data nothing uses any more.

<a id="interface-Released"></a>

**`Released`** · `src/lib/content/references.py:164-183` · class · ×5 files · ×17 uses

```python
class Released
```

What a delete let go of, for `References.release` once the delete committed.

- `owned`: keys of the deleted item's own data, deleted unless another chat shows them
- `refs`: keys and paths the item referenced, deleted once nothing uses them
- `chats`: the deleted chats as `(chat_id, project slug)`, whose uploads go with them unless another chat shows them
- `uploads`: `upload_id` of what the deleted chats showed
- `sandbox_assets`: SHA-256 of the sandbox files the deleted chats showed, left to `ChatCleanup`

<a id="interface-is_project_document"></a>

**`is_project_document`** · `src/lib/content/references.py:136-138` · function · ×3 files · ×4 uses

```python
def is_project_document(key: str) -> bool
```

<a id="interface-UNSUPPORTED_CANVAS_COLLECTIONS"></a>

**`UNSUPPORTED_CANVAS_COLLECTIONS`** · `src/lib/content/references.py:53` · constant · ×1 files · ×1 uses

```python
UNSUPPORTED_CANVAS_COLLECTIONS
```

<a id="interface-annotation_canvas"></a>

**`annotation_canvas`** · `src/lib/content/references.py:146-160` · function · ×1 files · ×1 uses

```python
def annotation_canvas(docs: DataStore, sha256: str, host: str | None = None) -> str
```

Key of the annotation canvas of the PDF with *sha256*, created on first use. It stays while the file *host* has that hash.

<a id="interface-canvas_meta"></a>

**`canvas_meta`** · `src/lib/content/references.py:84-86` · function · ×1 files · ×1 uses

```python
def canvas_meta(document: object) -> Meta
```

The meta stored beside a canvas.

<a id="interface-canvas_refs"></a>

**`canvas_refs`** · `src/lib/content/references.py:65-81` · function · ×0 files · ×0 uses

```python
def canvas_refs(document: object) -> list[str]
```

Paths the frames and attachments of a parsed canvas point at, nested inline canvases included.

<a id="interface-log"></a>

**`log`** · `src/lib/content/references.py:48` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-main"></a>

**`main`** · `src/lib/content/references.py:476-492` · function · ×0 files · ×0 uses

```python
def main() -> None
```

Print, per user, the derived data and uploads no stored item uses any more, with their sizes.
