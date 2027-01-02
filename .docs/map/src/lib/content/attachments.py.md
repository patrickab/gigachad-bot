# `src/lib/content/attachments.py`

Takes chat uploads and references to files and project PDFs, and gives their text for the model.

Consumes:
- The user's asset store and the shared PDF library of attachment_materialize
- MinerU for parsing uploads, and the extraction queue's parse lock and record of failures

Provides:
- Stored uploads with collision-free names (`img-NN` for images, `name (N)` otherwise)
- For references to files and PDFs: the PDF's markdown when cached, else a queued extraction
- Parsing of uploads right away, past the background queue, for those without cached markdown

Invariants:
- Uploads are named and stored under one cross-process lock for all chats, as they share the PDF library
- An upload is parsed only under the extraction queue's parse lock, and looked up again once the lock is held, since it may have been extracted meanwhile

Facts:
- An upload whose markdown is already there is answered without waiting for the parse lock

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
| [`sync_pdf`](#interface-sync_pdf) | function | ×3 | ×4 | Store a PDF in the library and return its markdown, or None and its extraction is queued. | `src/lib/content/attachments.py:81-87` |
| [`AttachResult`](#interface-AttachResult) | class | ×2 | ×6 |  | `src/lib/content/attachments.py:40-50` |
| [`kind_of`](#interface-kind_of) | function | ×2 | ×5 | The kind of an attachment by its *mime* and suffix. An image is only known by its *mime*. | `src/lib/content/attachments.py:69-78` |
| [`ChatUploads`](#interface-ChatUploads) | class | ×1 | ×3 | The files uploaded into one chat. A filename that leaves the chat's folder raises `InvalidStorageKey`. | `src/lib/content/attachments.py:132-251` |
| [`attach_host_file`](#interface-attach_host_file) | function | ×1 | ×1 | A mounted *file* as a live reference: a PDF with its markdown if extracted, anything else with its text if UTF-8. | `src/lib/content/attachments.py:99-106` |
| [`attach_library_pdf`](#interface-attach_library_pdf) | function | ×1 | ×1 | The library PDF at *path* (`PDFs/&lt;name>`, as older chats name it). Raises `StorageNotFoundError` when it is gone. | `src/lib/content/attachments.py:116-125` |
| [`attach_project_pdf`](#interface-attach_project_pdf) | function | ×1 | ×1 | The project PDF *key*, whose bytes are *content*, as a live reference with its markdown if extracted. | `src/lib/content/attachments.py:109-113` |
| [`read_text_or_none`](#interface-read_text_or_none) | function | ×1 | ×1 | None when *path* is not UTF-8. | `src/lib/content/attachments.py:61-66` |
| [`AttachmentKind`](#interface-AttachmentKind) | constant | ×0 | ×0 |  | `src/lib/content/attachments.py:35` |
| [`decode_text`](#interface-decode_text) | function | ×0 | ×0 | None when *content* is not UTF-8. | `src/lib/content/attachments.py:53-58` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/content/attachments.py:33` |

<a id="interface-sync_pdf"></a>

**`sync_pdf`** · `src/lib/content/attachments.py:81-87` · function · ×3 files · ×4 uses

```python
def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None
```

Store a PDF in the library and return its markdown, or None and its extraction is queued.

*on_markdown* receives the markdown now or after the extraction.

<a id="interface-AttachResult"></a>

**`AttachResult`** · `src/lib/content/attachments.py:40-50` · class · ×2 files · ×6 uses

```python
class AttachResult(BaseModel)
```

<a id="interface-kind_of"></a>

**`kind_of`** · `src/lib/content/attachments.py:69-78` · function · ×2 files · ×5 uses

```python
def kind_of(name: str, mime: str = "") -> AttachmentKind
```

The kind of an attachment by its *mime* and suffix. An image is only known by its *mime*.

<a id="interface-ChatUploads"></a>

**`ChatUploads`** · `src/lib/content/attachments.py:132-251` · class · ×1 files · ×3 uses

```python
class ChatUploads
```

The files uploaded into one chat. A filename that leaves the chat's folder raises `InvalidStorageKey`.

<a id="interface-attach_host_file"></a>

**`attach_host_file`** · `src/lib/content/attachments.py:99-106` · function · ×1 files · ×1 uses

```python
def attach_host_file(assets: AssetStore, file: Path) -> AttachResult
```

A mounted *file* as a live reference: a PDF with its markdown if extracted, anything else with its text if UTF-8.

<a id="interface-attach_library_pdf"></a>

**`attach_library_pdf`** · `src/lib/content/attachments.py:116-125` · function · ×1 files · ×1 uses

```python
def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult
```

The library PDF at *path* (`PDFs/<name>`, as older chats name it). Raises `StorageNotFoundError` when it is gone.

<a id="interface-attach_project_pdf"></a>

**`attach_project_pdf`** · `src/lib/content/attachments.py:109-113` · function · ×1 files · ×1 uses

```python
def attach_project_pdf(assets: AssetStore, key: str, content: bytes) -> AttachResult
```

The project PDF *key*, whose bytes are *content*, as a live reference with its markdown if extracted.

<a id="interface-read_text_or_none"></a>

**`read_text_or_none`** · `src/lib/content/attachments.py:61-66` · function · ×1 files · ×1 uses

```python
def read_text_or_none(path: Path) -> str | None
```

None when *path* is not UTF-8.

<a id="interface-AttachmentKind"></a>

**`AttachmentKind`** · `src/lib/content/attachments.py:35` · constant · ×0 files · ×0 uses

```python
AttachmentKind
```

<a id="interface-decode_text"></a>

**`decode_text`** · `src/lib/content/attachments.py:53-58` · function · ×0 files · ×0 uses

```python
def decode_text(content: bytes) -> str | None
```

None when *content* is not UTF-8.

<a id="interface-log"></a>

**`log`** · `src/lib/content/attachments.py:33` · constant · ×0 files · ×0 uses

```python
log
```
