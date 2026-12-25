# `src/lib/attachments.py`

Handles files attached to chats: uploads, their parsed text, and mounted files and project PDFs referenced in place.

Uploads belong to one chat; a file from a mounted folder or a PDF stored in a project is attached as a live reference that is read again later. PDFs also go into the user's shared library, where their extracted markdown is cached.

Consumes:
- The user's asset store for uploads
- The shared PDF library for cached markdown and extraction
- The extraction queue's memory of recent failures
- MinerU, which needs a real file on disk and can be cancelled
- The cross-process lock, under which uploads are named and stored

Provides:
- One result shape for every attached file: name, type, inline text or parsed markdown
- Whether a PDF's extraction failed: recently for a PDF attached as a reference, in this parse for an upload
- Upload names not yet taken in the chat: `img-NN` for images, `stem (N)` for the rest, unless overwriting is asked for
- The storage key of an upload; none when it is not stored

Invariants:
- A filename that would escape the chat's folder is refused
- Finding a free upload name and writing the upload happen under one lock over all backend processes, so uploads sent together get different names
- Storing an upload blocks its thread while another is stored, so it must run off the event loop
- A mounted or project PDF is synced into the library before its markdown is looked up there, since the library is keyed by name alone
- Store and file work of a parse runs off the event loop, except creating and removing its temporary folder

Facts:
- The upload lock is one for all chats, because chats share the PDF library an upload also writes
- Another chat can replace the library PDF of the same name: an upload then gets its own parse, which is not stored in the library
- Parsed markdown is never stored beside the upload: `<stem>.md` there is a file of the user's own
- A failed MinerU parse returns the attachment without text and with `extractionFailed` set instead of raising; a missing upload returns without text and without that mark
- A cancel ends the batch with the results so far
- A library key `PDFs/<name>` is still accepted because older chats stored it

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/asset_store.py`](asset_store.py.md)
- [`src/lib/attachment_materialize.py`](attachment_materialize.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/extract_queue.py`](extract_queue.py.md)
- [`src/lib/file_lock.py`](file_lock.py.md)
- [`src/lib/mime.py`](mime.py.md)
- [`src/lib/mineru.py`](mineru.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../backend/routes/file_attach.py.md)
- [`src/backend/routes/files.py`](../backend/routes/files.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sync_pdf`](#interface-sync_pdf) | function | ×3 | ×4 | Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached. | `src/lib/attachments.py:76-82` |
| [`AttachResult`](#interface-AttachResult) | class | ×2 | ×6 |  | `src/lib/attachments.py:37-45` |
| [`kind_of`](#interface-kind_of) | function | ×2 | ×5 | What an attachment is, by *mime* when given, else by the suffix of *name* alone. | `src/lib/attachments.py:64-73` |
| [`ChatUploads`](#interface-ChatUploads) | class | ×1 | ×3 | The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey. | `src/lib/attachments.py:125-244` |
| [`attach_host_file`](#interface-attach_host_file) | function | ×1 | ×1 | A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text. | `src/lib/attachments.py:91-98` |
| [`attach_library_pdf`](#interface-attach_library_pdf) | function | ×1 | ×1 | A library PDF key (`PDFs/&lt;name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError. | `src/lib/attachments.py:108-117` |
| [`attach_project_pdf`](#interface-attach_project_pdf) | function | ×1 | ×1 | The stored project PDF *key* with its cached markdown, its bytes *content* first synced into the shared library. | `src/lib/attachments.py:101-105` |
| [`read_text_or_none`](#interface-read_text_or_none) | function | ×1 | ×1 | The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8. | `src/lib/attachments.py:56-61` |
| [`AttachmentKind`](#interface-AttachmentKind) | constant | ×0 | ×0 |  | `src/lib/attachments.py:32` |
| [`decode_text`](#interface-decode_text) | function | ×0 | ×0 | The UTF-8 text of *content*, `None` when it is not valid UTF-8. | `src/lib/attachments.py:48-53` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/attachments.py:30` |

<a id="interface-sync_pdf"></a>

**`sync_pdf`** · `src/lib/attachments.py:76-82` · function · ×3 files · ×4 uses

```python
def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None
```

Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached.

*on_markdown* receives the markdown once it is cached, see `materialize`.

<a id="interface-AttachResult"></a>

**`AttachResult`** · `src/lib/attachments.py:37-45` · class · ×2 files · ×6 uses

```python
class AttachResult(BaseModel)
```

<a id="interface-kind_of"></a>

**`kind_of`** · `src/lib/attachments.py:64-73` · function · ×2 files · ×5 uses

```python
def kind_of(name: str, mime: str = "") -> AttachmentKind
```

What an attachment is, by *mime* when given, else by the suffix of *name* alone.

<a id="interface-ChatUploads"></a>

**`ChatUploads`** · `src/lib/attachments.py:125-244` · class · ×1 files · ×3 uses

```python
class ChatUploads
```

The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey.

<a id="interface-attach_host_file"></a>

**`attach_host_file`** · `src/lib/attachments.py:91-98` · function · ×1 files · ×1 uses

```python
def attach_host_file(assets: AssetStore, file: Path) -> AttachResult
```

A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text.

<a id="interface-attach_library_pdf"></a>

**`attach_library_pdf`** · `src/lib/attachments.py:108-117` · function · ×1 files · ×1 uses

```python
def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult
```

A library PDF key (`PDFs/<name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError.

<a id="interface-attach_project_pdf"></a>

**`attach_project_pdf`** · `src/lib/attachments.py:101-105` · function · ×1 files · ×1 uses

```python
def attach_project_pdf(assets: AssetStore, key: str, content: bytes) -> AttachResult
```

The stored project PDF *key* with its cached markdown, its bytes *content* first synced into the shared library.

<a id="interface-read_text_or_none"></a>

**`read_text_or_none`** · `src/lib/attachments.py:56-61` · function · ×1 files · ×1 uses

```python
def read_text_or_none(path: Path) -> str | None
```

The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8.

<a id="interface-AttachmentKind"></a>

**`AttachmentKind`** · `src/lib/attachments.py:32` · constant · ×0 files · ×0 uses

```python
AttachmentKind
```

<a id="interface-decode_text"></a>

**`decode_text`** · `src/lib/attachments.py:48-53` · function · ×0 files · ×0 uses

```python
def decode_text(content: bytes) -> str | None
```

The UTF-8 text of *content*, `None` when it is not valid UTF-8.

<a id="interface-log"></a>

**`log`** · `src/lib/attachments.py:30` · constant · ×0 files · ×0 uses

```python
log
```
