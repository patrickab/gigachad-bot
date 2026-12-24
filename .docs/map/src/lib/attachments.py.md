# `src/lib/attachments.py`

Handles files attached to chats: uploads, their parsed text, and files referenced from mounted folders.

Uploads belong to one chat; a file from a mounted folder is attached as a live reference that is read again later. PDFs also go into the user's shared library, where their extracted markdown is cached.

Consumes:
- The user's asset store for uploads
- The shared PDF library for cached markdown and extraction
- MinerU, which needs a real file on disk and can be cancelled

Provides:
- One result shape for every attached file: name, type, inline text or parsed markdown
- Upload names that never collide: `img-NN` for images, `stem (N)` for the rest, unless overwriting is asked for
- The storage keys that deleting an upload has to remove, its markdown included

Invariants:
- A filename that would escape the chat's folder is refused
- Store and file work of a parse runs off the event loop

Facts:
- An uploaded PDF is stored in the library without dropping markdown cached under the same name, so a different PDF of that name gets the old text when parsed
- The parsed markdown is stored as `<stem>.md` beside the upload, the same key an uploaded `<stem>.md` has
- A failed or missing parse returns the attachment without text instead of raising; a cancel ends the batch with the results so far
- A library key `PDFs/<name>` is still accepted because older chats stored it

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/asset_store.py`](asset_store.py.md)
- [`src/lib/attachment_materialize.py`](attachment_materialize.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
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
| [`sync_pdf`](#interface-sync_pdf) | function | ×3 | ×4 | Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached. | `src/lib/attachments.py:72-78` |
| [`AttachResult`](#interface-AttachResult) | class | ×2 | ×6 |  | `src/lib/attachments.py:35-41` |
| [`kind_of`](#interface-kind_of) | function | ×2 | ×4 | What an attachment is, by *mime* when given, else by the suffix of *name* alone. | `src/lib/attachments.py:60-69` |
| [`ChatUploads`](#interface-ChatUploads) | class | ×1 | ×3 | The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey. | `src/lib/attachments.py:110-228` |
| [`attach_host_file`](#interface-attach_host_file) | function | ×1 | ×1 | A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text. | `src/lib/attachments.py:81-88` |
| [`attach_library_pdf`](#interface-attach_library_pdf) | function | ×1 | ×1 | A library PDF key (`PDFs/&lt;name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError. | `src/lib/attachments.py:91-101` |
| [`read_text_or_none`](#interface-read_text_or_none) | function | ×1 | ×1 | The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8. | `src/lib/attachments.py:52-57` |
| [`AttachmentKind`](#interface-AttachmentKind) | constant | ×0 | ×0 |  | `src/lib/attachments.py:30` |
| [`decode_text`](#interface-decode_text) | function | ×0 | ×0 | The UTF-8 text of *content*, `None` when it is not valid UTF-8. | `src/lib/attachments.py:44-49` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/attachments.py:28` |

<a id="interface-sync_pdf"></a>

**`sync_pdf`** · `src/lib/attachments.py:72-78` · function · ×3 files · ×4 uses

```python
def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None
```

Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached.

*on_markdown* receives the markdown once it is cached, see `materialize`.

<a id="interface-AttachResult"></a>

**`AttachResult`** · `src/lib/attachments.py:35-41` · class · ×2 files · ×6 uses

```python
class AttachResult(BaseModel)
```

<a id="interface-kind_of"></a>

**`kind_of`** · `src/lib/attachments.py:60-69` · function · ×2 files · ×4 uses

```python
def kind_of(name: str, mime: str = "") -> AttachmentKind
```

What an attachment is, by *mime* when given, else by the suffix of *name* alone.

<a id="interface-ChatUploads"></a>

**`ChatUploads`** · `src/lib/attachments.py:110-228` · class · ×1 files · ×3 uses

```python
class ChatUploads
```

The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey.

<a id="interface-attach_host_file"></a>

**`attach_host_file`** · `src/lib/attachments.py:81-88` · function · ×1 files · ×1 uses

```python
def attach_host_file(assets: AssetStore, file: Path) -> AttachResult
```

A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text.

<a id="interface-attach_library_pdf"></a>

**`attach_library_pdf`** · `src/lib/attachments.py:91-101` · function · ×1 files · ×1 uses

```python
def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult
```

A library PDF key (`PDFs/<name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError.

<a id="interface-read_text_or_none"></a>

**`read_text_or_none`** · `src/lib/attachments.py:52-57` · function · ×1 files · ×1 uses

```python
def read_text_or_none(path: Path) -> str | None
```

The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8.

<a id="interface-AttachmentKind"></a>

**`AttachmentKind`** · `src/lib/attachments.py:30` · constant · ×0 files · ×0 uses

```python
AttachmentKind
```

<a id="interface-decode_text"></a>

**`decode_text`** · `src/lib/attachments.py:44-49` · function · ×0 files · ×0 uses

```python
def decode_text(content: bytes) -> str | None
```

The UTF-8 text of *content*, `None` when it is not valid UTF-8.

<a id="interface-log"></a>

**`log`** · `src/lib/attachments.py:28` · constant · ×0 files · ×0 uses

```python
log
```
