# `src/lib/references.py`

Works out which stored files are still used, and deletes derived data once a delete leaves it unused.
Entry: Command `python -m lib.references --dry-run`: lists unused stored data per user

Chats, projects, canvases and uploads share library PDFs, PDF annotations and project documents, so deleting one item must not remove what another still uses. Deletes of chats, projects, documents and uploads hand over what they let go of; the cleanup removes the item's own data, except uploads another chat still shows, then sweeps in rounds, each deleted key releasing what it held in turn. Failures after the item's own data is gone are only logged, and a dry-run command lists what stayed behind, except workbench folders.

Consumes:
- Reference lists stored in document metadata, so a delete reads the bodies of holders only where that metadata is missing or out of date
- The user's documents, assets, chat metadata and sandbox records
- Host PDFs on disk, which are hashed but never written
- Workbench document folders on disk and the chat links to them

Provides:
- The cleanup that deletes of chats, projects, documents and uploads run
- The annotation canvas of a PDF, created on first use and remembering the host file opened with it
- Reference metadata for canvases, nested ones included
- Lists and sizes of unused data, unsaved chats' uploads and unsaved chats' sandbox records

Invariants:
- Callers that delete or unlink something themselves run the cleanup only after that committed, so a failed delete loses no shared data; notes and single uploads are deleted by the cleanup itself, before anything shared
- Only library PDFs, annotation canvases and project documents are deleted by the sweep
- Notes canvases always count as users; project canvases count only while something in use references them
- A chat upload is deleted only when no stored chat, or on removing one attachment no other chat, shows it

State:
- Hashes of host files in a process-wide memory of bounded size, keyed by path, modification time and size; failed reads are not remembered

Facts:
- A host file rewritten with the same size and modification time keeps its old hash until the process restarts or the entry is evicted
- An upload is matched to the chats showing it by chat id and file name, not by project: attachment URLs keep the project slug and server of upload time
- While any stored chat is unreadable no chat upload is deleted, and an attachment without an upload URL or `vaultPath` keeps every upload of its file name
- Deleting one attachment ignores the one chat the upload belongs to, because that chat is saved without the attachment only later
- An upload whose own chat is gone is deleted when the last chat showing it is deleted
- Chat metadata lists references (`vaultPath`, the library copy of a PDF) and shown uploads apart: `refs` and `uploads`
- A workbench folder is deleted from disk as a whole, and stays while any chat, project or canvas in use references something inside it, not only a project
- An annotation canvas is tied to a PDF's content hash, so it stays while any stored PDF, referenced host PDF or recorded host file has that hash
- Library PDFs are matched by file name, so a referenced host PDF of the same name keeps one alive
- When recording a host file the canvas hash is read first, so metadata written against changed content is dropped
- Older canvases name their collections differently; both sets of names are read
- MinerU output (text extracted from PDFs) is never deleted by this cleanup; it goes when a library PDF is replaced by one with other content
- Sandbox files deleted chats showed are only recorded in the release; the sandbox service deletes them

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

- [`scripts/compact_stored_data.py`](../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../backend/routes/file_attach.py.md)
- [`src/backend/routes/files.py`](../backend/routes/files.py.md)
- [`src/backend/routes/fileviewer.py`](../backend/routes/fileviewer.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/canvas_store.py`](canvas_store.py.md)
- [`src/lib/chat_cleanup.py`](chat_cleanup.py.md)
- [`src/lib/chat_store.py`](chat_store.py.md)
- [`src/lib/document_service.py`](document_service.py.md)
- [`src/lib/project_store.py`](project_store.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`References`](#interface-References) | class | ×5 | ×8 | One user's references, and the release of derived data nothing uses any more. | `src/lib/references.py:299-510` |
| [`Released`](#interface-Released) | class | ×5 | ×17 | What a delete let go of, cleaned up by `References.release` once the delete committed. | `src/lib/references.py:185-205` |
| [`is_project_document`](#interface-is_project_document) | function | ×3 | ×4 |  | `src/lib/references.py:157-159` |
| [`canvas_meta`](#interface-canvas_meta) | function | ×2 | ×2 | The meta stored beside a canvas: its references. | `src/lib/references.py:105-107` |
| [`annotation_canvas`](#interface-annotation_canvas) | function | ×1 | ×1 | The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with… | `src/lib/references.py:167-181` |
| [`canvas_refs`](#interface-canvas_refs) | function | ×0 | ×0 | Paths the frames and attachments of a parsed canvas point at, nested inline canvases included. | `src/lib/references.py:86-102` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/references.py:70` |
| [`main`](#interface-main) | function | ×0 | ×0 | Print, per user, the derived data and uploads no stored item uses any more, with their sizes. | `src/lib/references.py:523-540` |

<a id="interface-References"></a>

**`References`** · `src/lib/references.py:299-510` · class · ×5 files · ×8 uses

```python
class References
```

One user's references, and the release of derived data nothing uses any more.

<a id="interface-Released"></a>

**`Released`** · `src/lib/references.py:185-205` · class · ×5 files · ×17 uses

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

**`is_project_document`** · `src/lib/references.py:157-159` · function · ×3 files · ×4 uses

```python
def is_project_document(key: str) -> bool
```

<a id="interface-canvas_meta"></a>

**`canvas_meta`** · `src/lib/references.py:105-107` · function · ×2 files · ×2 uses

```python
def canvas_meta(document: object) -> Meta
```

The meta stored beside a canvas: its references.

<a id="interface-annotation_canvas"></a>

**`annotation_canvas`** · `src/lib/references.py:167-181` · function · ×1 files · ×1 uses

```python
def annotation_canvas(docs: DataStore, sha256: str, host: str | None = None) -> str
```

The annotation canvas key of the PDF with *sha256*, created empty on first use, recording the *host* file opened with it.

<a id="interface-canvas_refs"></a>

**`canvas_refs`** · `src/lib/references.py:86-102` · function · ×0 files · ×0 uses

```python
def canvas_refs(document: object) -> list[str]
```

Paths the frames and attachments of a parsed canvas point at, nested inline canvases included.

<a id="interface-log"></a>

**`log`** · `src/lib/references.py:70` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-main"></a>

**`main`** · `src/lib/references.py:523-540` · function · ×0 files · ×0 uses

```python
def main() -> None
```

Print, per user, the derived data and uploads no stored item uses any more, with their sizes.
