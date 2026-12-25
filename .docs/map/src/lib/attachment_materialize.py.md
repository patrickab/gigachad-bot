# `src/lib/attachment_materialize.py`

Keeps each user's shared PDF library: the PDFs, their extracted markdown and images, and the Nextcloud copy.

Text and images are extracted from a PDF by MinerU, and the result is stored once per user, so that every chat and document using the PDF shares it. The attachment and document code asks here for a PDF's markdown; when none is stored yet, a background extraction is normally queued. This is the one place that stores content in the library's PDF and MinerU folders in the database; the workbench writes Nextcloud copies too, and the reference cleanup deletes unused library PDFs.

Consumes:
- The user's asset store, the authority for the library
- The background extraction queue, which reads the PDF through a callback when its turn comes and hands back a markdown file and an images folder
- The Nextcloud documents folder, written as a mirror and read only to restore missing images

Provides:
- Cached markdown for a PDF, or on a miss a queued extraction that reports the markdown once done
- Replacing a changed PDF together with dropping its old markdown and images
- A check whether the stored extraction of a name belongs to given bytes
- Images missing from the database restored from their Nextcloud copy

Invariants:
- A PDF's filename is its identity: storing the same name overwrites it
- A background extraction is thrown away when the library's PDF of that name was replaced or deleted meanwhile
- The caller stores the PDF before asking for its markdown: the queue reads the library copy later and skips it when its hash is another one
- Replacing a changed PDF drops the extraction before and after the write: before, so an interruption never leaves old text beside the new PDF; after, because a parse of the old PDF may have stored its text in between

State:
- PDFs, markdown and images as rows of the user's asset store; the Nextcloud files are copies, from which the workbench opens PDFs and their text

Facts:
- No markdown does not mean an extraction is running: bytes that failed recently are not queued again, and callers that parse themselves switch queueing off
- The queue calls back once per request for a PDF, and an open PDF is requested every few seconds: a background parse is written only when the library has no markdown yet, while each request still gets the markdown reported
- An empty markdown is a finished extraction, not a missing one
- Storing a PDF directly leaves its cached markdown in place, so changed content under a known name keeps the old extraction; only the replace and sync paths drop it
- The check against given bytes also says yes when the library holds no PDF of that name
- Storing a finished parse directly does not compare PDF hashes; the background path and the parse of chat uploads compare them before they store
- A Nextcloud copy that fails with an OS error is logged, never raised, because the database row counts
- A chat's parse batch shares one images folder, so only images named `<stem>-<n>` belong to a PDF
- Restoring also looks in the flat image folder that older extractions wrote

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/asset_store.py`](asset_store.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/extract_queue.py`](extract_queue.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/backend/routes/assets.py`](../backend/routes/assets.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/attachments.py`](attachments.py.md)
- [`src/lib/document_service.py`](document_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sync_library_pdf`](#interface-sync_library_pdf) | function | ×3 | ×5 | `replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*. | `src/lib/attachment_materialize.py:58-63` |
| [`OnMarkdown`](#interface-OnMarkdown) | constant | ×1 | ×1 |  | `src/lib/attachment_materialize.py:24` |
| [`is_library_pdf`](#interface-is_library_pdf) | function | ×1 | ×2 | Whether the library's extraction of *name* belongs to *content*: its PDF is the same file, or was never stored. | `src/lib/attachment_materialize.py:53-55` |
| [`materialize`](#interface-materialize) | function | ×1 | ×3 | This user's cached MinerU markdown for the PDF *name*, or None on a cache miss. | `src/lib/attachment_materialize.py:152-169` |
| [`replace_library_pdf`](#interface-replace_library_pdf) | function | ×1 | ×1 | Store and mirror the PDF *name*, dropping its cached extraction when *content* changed. | `src/lib/attachment_materialize.py:66-78` |
| [`restore_library_image`](#interface-restore_library_image) | function | ×1 | ×1 | Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy. | `src/lib/attachment_materialize.py:100-117` |
| [`store_library_output`](#interface-store_library_output) | function | ×1 | ×1 | Persist a completed MinerU parse into this user's shared library cache. | `src/lib/attachment_materialize.py:88-97` |
| [`cached_markdown`](#interface-cached_markdown) | function | ×0 | ×0 | This user's cached MinerU markdown for the PDF *name*, or None when it is not extracted yet. | `src/lib/attachment_materialize.py:144-149` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/attachment_materialize.py:21` |
| [`store_library_pdf`](#interface-store_library_pdf) | function | ×0 | ×0 | Store (or refresh) a PDF in the shared per-user library and mirror it. | `src/lib/attachment_materialize.py:38-44` |

<a id="interface-sync_library_pdf"></a>

**`sync_library_pdf`** · `src/lib/attachment_materialize.py:58-63` · function · ×3 files · ×5 uses

```python
def sync_library_pdf(assets: AssetStore, name: str, content: bytes) -> str
```

`replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*.

<a id="interface-OnMarkdown"></a>

**`OnMarkdown`** · `src/lib/attachment_materialize.py:24` · constant · ×1 files · ×1 uses

```python
OnMarkdown
```

<a id="interface-is_library_pdf"></a>

**`is_library_pdf`** · `src/lib/attachment_materialize.py:53-55` · function · ×1 files · ×2 uses

```python
def is_library_pdf(assets: AssetStore, name: str, content: bytes) -> bool
```

Whether the library's extraction of *name* belongs to *content*: its PDF is the same file, or was never stored.

<a id="interface-materialize"></a>

**`materialize`** · `src/lib/attachment_materialize.py:152-169` · function · ×1 files · ×3 uses

```python
def materialize(
    name: str, sha256: str, assets: AssetStore, *, enqueue_on_miss: bool = True, on_markdown: OnMarkdown | None = None
) -> str | None
```

This user's cached MinerU markdown for the PDF *name*, or None on a cache miss.

- A miss queues background extraction unless *enqueue_on_miss* is False (for callers that parse synchronously)
  or these bytes failed recently (`extract_queue.has_failed`)
- *on_markdown* receives the markdown once it is cached: now on a hit, after the background extraction otherwise
- Extraction reads the library copy when its turn comes, so the caller stores it first; *sha256* is that copy's hash

<a id="interface-replace_library_pdf"></a>

**`replace_library_pdf`** · `src/lib/attachment_materialize.py:66-78` · function · ×1 files · ×1 uses

```python
def replace_library_pdf(assets: AssetStore, name: str, content: bytes) -> None
```

Store and mirror the PDF *name*, dropping its cached extraction when *content* changed.

- The next `materialize` then extracts it again
- The extraction goes first: an interruption costs a new extraction, never leaves old text beside the new PDF
- And once more afterwards: a parse of the old PDF may have stored its text until the new one was in place

<a id="interface-restore_library_image"></a>

**`restore_library_image`** · `src/lib/attachment_materialize.py:100-117` · function · ×1 files · ×1 uses

```python
def restore_library_image(assets: AssetStore, logical_path: str) -> Asset | None
```

Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy.

- Looks at the mirror layout `Mineru/images/<stem>/<name>`, then the flat `Mineru/images/<name>` older extractions wrote
- Lets a migrated database fill images it lacks on first open, without moving folders

<a id="interface-store_library_output"></a>

**`store_library_output`** · `src/lib/attachment_materialize.py:88-97` · function · ×1 files · ×1 uses

```python
def store_library_output(assets: AssetStore, stem: str, md_path: Path, images_dir: Path) -> None
```

Persist a completed MinerU parse into this user's shared library cache.

<a id="interface-cached_markdown"></a>

**`cached_markdown`** · `src/lib/attachment_materialize.py:144-149` · function · ×0 files · ×0 uses

```python
def cached_markdown(assets: AssetStore, name: str) -> str | None
```

This user's cached MinerU markdown for the PDF *name*, or None when it is not extracted yet.

<a id="interface-log"></a>

**`log`** · `src/lib/attachment_materialize.py:21` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-store_library_pdf"></a>

**`store_library_pdf`** · `src/lib/attachment_materialize.py:38-44` · function · ×0 files · ×0 uses

```python
def store_library_pdf(assets: AssetStore, name: str, content: bytes) -> Asset
```

Store (or refresh) a PDF in the shared per-user library and mirror it.

The filename is the document's identity, so re-storing a name overwrites it.
