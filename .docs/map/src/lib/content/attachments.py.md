# `src/lib/content/attachments.py`

Takes chat uploads and references to files and project PDFs, and gives their text for the model.

Consumes:
- The user's asset store and the shared PDF library of attachment_materialize
- The MinerU extraction queue

Provides:
- Stored uploads with collision-free names (`img-NN` for images, `name (N)` otherwise)
- PDF markdown when cached, else a queued extraction

Invariants:
- Uploads are named and stored under one cross-process lock for all chats, as they share the PDF library

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/content/attachment_materialize.py`](attachment_materialize.py.md)
- [`src/lib/content/extract_queue.py`](extract_queue.py.md)
- [`src/lib/content/mineru.py`](mineru.py.md)
- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)
- [`src/lib/foundation/heavy_jobs.py`](../foundation/heavy_jobs.py.md)
- [`src/lib/foundation/mime.py`](../foundation/mime.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../../backend/routes/file_attach.py.md)
- [`src/backend/routes/files.py`](../../backend/routes/files.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sync_pdf`](#interface-sync_pdf) | function | ×3 | ×4 | Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached. | `src/lib/content/attachments.py:79-85` |
| [`AttachResult`](#interface-AttachResult) | class | ×2 | ×6 |  | `src/lib/content/attachments.py:38-48` |
| [`kind_of`](#interface-kind_of) | function | ×2 | ×5 | What an attachment is, by *mime* when given, else by the suffix of *name* alone. | `src/lib/content/attachments.py:67-76` |
| [`ChatUploads`](#interface-ChatUploads) | class | ×1 | ×3 | The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey. | `src/lib/content/attachments.py:131-253` |
| [`attach_host_file`](#interface-attach_host_file) | function | ×1 | ×1 | A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text. | `src/lib/content/attachments.py:97-104` |
| [`attach_library_pdf`](#interface-attach_library_pdf) | function | ×1 | ×1 | A library PDF key (`PDFs/&lt;name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError. | `src/lib/content/attachments.py:114-123` |
| [`attach_project_pdf`](#interface-attach_project_pdf) | function | ×1 | ×1 | The stored project PDF *key* with its cached markdown, its bytes *content* first synced into the shared library. | `src/lib/content/attachments.py:107-111` |
| [`read_text_or_none`](#interface-read_text_or_none) | function | ×1 | ×1 | The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8. | `src/lib/content/attachments.py:59-64` |
| [`AttachmentKind`](#interface-AttachmentKind) | constant | ×0 | ×0 |  | `src/lib/content/attachments.py:33` |
| [`decode_text`](#interface-decode_text) | function | ×0 | ×0 | The UTF-8 text of *content*, `None` when it is not valid UTF-8. | `src/lib/content/attachments.py:51-56` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/content/attachments.py:31` |

<a id="interface-sync_pdf"></a>

**`sync_pdf`** · `src/lib/content/attachments.py:79-85` · function · ×3 files · ×4 uses

```python
def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None
```

Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached.

*on_markdown* receives the markdown once it is cached, see `materialize`.

<a id="interface-AttachResult"></a>

**`AttachResult`** · `src/lib/content/attachments.py:38-48` · class · ×2 files · ×6 uses

```python
class AttachResult(BaseModel)
```

<a id="interface-kind_of"></a>

**`kind_of`** · `src/lib/content/attachments.py:67-76` · function · ×2 files · ×5 uses

```python
def kind_of(name: str, mime: str = "") -> AttachmentKind
```

What an attachment is, by *mime* when given, else by the suffix of *name* alone.

<a id="interface-ChatUploads"></a>

**`ChatUploads`** · `src/lib/content/attachments.py:131-253` · class · ×1 files · ×3 uses

```python
class ChatUploads
```

The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey.

<a id="interface-attach_host_file"></a>

**`attach_host_file`** · `src/lib/content/attachments.py:97-104` · function · ×1 files · ×1 uses

```python
def attach_host_file(assets: AssetStore, file: Path) -> AttachResult
```

A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text.

<a id="interface-attach_library_pdf"></a>

**`attach_library_pdf`** · `src/lib/content/attachments.py:114-123` · function · ×1 files · ×1 uses

```python
def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult
```

A library PDF key (`PDFs/<name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError.

<a id="interface-attach_project_pdf"></a>

**`attach_project_pdf`** · `src/lib/content/attachments.py:107-111` · function · ×1 files · ×1 uses

```python
def attach_project_pdf(assets: AssetStore, key: str, content: bytes) -> AttachResult
```

The stored project PDF *key* with its cached markdown, its bytes *content* first synced into the shared library.

<a id="interface-read_text_or_none"></a>

**`read_text_or_none`** · `src/lib/content/attachments.py:59-64` · function · ×1 files · ×1 uses

```python
def read_text_or_none(path: Path) -> str | None
```

The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8.

<a id="interface-AttachmentKind"></a>

**`AttachmentKind`** · `src/lib/content/attachments.py:33` · constant · ×0 files · ×0 uses

```python
AttachmentKind
```

<a id="interface-decode_text"></a>

**`decode_text`** · `src/lib/content/attachments.py:51-56` · function · ×0 files · ×0 uses

```python
def decode_text(content: bytes) -> str | None
```

The UTF-8 text of *content*, `None` when it is not valid UTF-8.

<a id="interface-log"></a>

**`log`** · `src/lib/content/attachments.py:31` · constant · ×0 files · ×0 uses

```python
log
```
