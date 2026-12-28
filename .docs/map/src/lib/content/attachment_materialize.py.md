# `src/lib/content/attachment_materialize.py`

Keeps each user's library of attached PDFs and their extracted markdown and images.

Consumes:
- The asset store and the MinerU extraction queue
- The mirror folder under Documents
- The cross-process file lock

Provides:
- Store or replace a library PDF, dropping its extraction and the mirrored copy of the markdown when the bytes change; the mirrored markdown stays when the mirrored PDF already holds the new bytes
- Cached markdown, or on a miss a queued extraction, which the queue skips for bytes that failed recently
- A queued request is answered from an extraction stored meanwhile, without a new parse
- A lock per PDF stem for callers that check a library PDF and then store or copy its extraction

Invariants:
- A PDF is known by its file name: another PDF stored under that name replaces the first
- Replacing a PDF and storing its parse each check and write under the extraction lock, so old text does not land beside a new PDF
- Replacing drops the old extraction before the new PDF is stored: an interruption costs a new extraction, never leaves old text beside the new PDF
- Storing a parse output does not take the lock itself: the caller holds it

Facts:
- The extraction lock is not reentrant and blocks the thread
- The mirror under Documents is read back to restore a MinerU image the database lacks and to compare the mirrored PDF before its markdown copy is deleted
- Instances share the Documents folder, so another instance may have mirrored the same PDF and its text already
- Dropping an extraction keeps the mirrored images, which older chats are restored from

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/content/extract_queue.py`](extract_queue.py.md)
- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`src/backend/routes/assets.py`](../../backend/routes/assets.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/content/attachments.py`](attachments.py.md)
- [`src/lib/content/document_service.py`](document_service.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cached_markdown`](#interface-cached_markdown) | function | ×3 | ×3 | The markdown of the PDF *name*, None when it is not extracted yet. | `src/lib/content/attachment_materialize.py:172-177` |
| [`sync_library_pdf`](#interface-sync_library_pdf) | function | ×3 | ×5 | `replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*. | `src/lib/content/attachment_materialize.py:51-57` |
| [`extraction_lock`](#interface-extraction_lock) | function | ×2 | ×2 | The lock to hold from checking the library PDF *name* until its extraction is stored or dropped. Not reentrant. | `src/lib/content/attachment_materialize.py:66-68` |
| [`OnMarkdown`](#interface-OnMarkdown) | constant | ×1 | ×1 |  | `src/lib/content/attachment_materialize.py:23` |
| [`is_library_pdf`](#interface-is_library_pdf) | function | ×1 | ×2 | Whether the library's PDF *name* is *content*. Also true when the library holds no PDF of this name. | `src/lib/content/attachment_materialize.py:46-48` |
| [`materialize`](#interface-materialize) | function | ×1 | ×2 | The markdown of the stored library PDF *name* with the hash *sha256*, or None and its extraction is queued. | `src/lib/content/attachment_materialize.py:180-193` |
| [`replace_library_pdf`](#interface-replace_library_pdf) | function | ×1 | ×1 | Store and mirror the PDF *name*, dropping its extraction when *content* changed. | `src/lib/content/attachment_materialize.py:60-63` |
| [`restore_library_image`](#interface-restore_library_image) | function | ×1 | ×1 | Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy. | `src/lib/content/attachment_materialize.py:117-131` |
| [`store_library_output`](#interface-store_library_output) | function | ×1 | ×1 | Store and mirror the markdown of the PDF *stem* and those images in *images_dir* that are named `&lt;stem>-&lt;n>`. | `src/lib/content/attachment_materialize.py:105-114` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/content/attachment_materialize.py:20` |
| [`store_library_pdf`](#interface-store_library_pdf) | function | ×0 | ×0 | Store and mirror the PDF *name*. An extraction of an earlier PDF of this name stays: see `replace_library_pdf`. | `src/lib/content/attachment_materialize.py:34-38` |

<a id="interface-cached_markdown"></a>

**`cached_markdown`** · `src/lib/content/attachment_materialize.py:172-177` · function · ×3 files · ×3 uses

```python
def cached_markdown(assets: AssetStore, name: str) -> str | None
```

The markdown of the PDF *name*, None when it is not extracted yet.

<a id="interface-sync_library_pdf"></a>

**`sync_library_pdf`** · `src/lib/content/attachment_materialize.py:51-57` · function · ×3 files · ×5 uses

```python
def sync_library_pdf(assets: AssetStore, name: str, content: bytes) -> str
```

`replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*.

<a id="interface-extraction_lock"></a>

**`extraction_lock`** · `src/lib/content/attachment_materialize.py:66-68` · function · ×2 files · ×2 uses

```python
def extraction_lock(name: str) -> AbstractContextManager[None]
```

The lock to hold from checking the library PDF *name* until its extraction is stored or dropped. Not reentrant.

<a id="interface-OnMarkdown"></a>

**`OnMarkdown`** · `src/lib/content/attachment_materialize.py:23` · constant · ×1 files · ×1 uses

```python
OnMarkdown
```

<a id="interface-is_library_pdf"></a>

**`is_library_pdf`** · `src/lib/content/attachment_materialize.py:46-48` · function · ×1 files · ×2 uses

```python
def is_library_pdf(assets: AssetStore, name: str, content: bytes) -> bool
```

Whether the library's PDF *name* is *content*. Also true when the library holds no PDF of this name.

<a id="interface-materialize"></a>

**`materialize`** · `src/lib/content/attachment_materialize.py:180-193` · function · ×1 files · ×2 uses

```python
def materialize(name: str, sha256: str, assets: AssetStore, *, on_markdown: OnMarkdown | None = None) -> str | None
```

The markdown of the stored library PDF *name* with the hash *sha256*, or None and its extraction is queued.

*on_markdown* receives the markdown now or after the extraction. A PDF that failed recently is not queued again.

<a id="interface-replace_library_pdf"></a>

**`replace_library_pdf`** · `src/lib/content/attachment_materialize.py:60-63` · function · ×1 files · ×1 uses

```python
def replace_library_pdf(assets: AssetStore, name: str, content: bytes) -> None
```

Store and mirror the PDF *name*, dropping its extraction when *content* changed.

<a id="interface-restore_library_image"></a>

**`restore_library_image`** · `src/lib/content/attachment_materialize.py:117-131` · function · ×1 files · ×1 uses

```python
def restore_library_image(assets: AssetStore, logical_path: str) -> Asset | None
```

Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy.

<a id="interface-store_library_output"></a>

**`store_library_output`** · `src/lib/content/attachment_materialize.py:105-114` · function · ×1 files · ×1 uses

```python
def store_library_output(assets: AssetStore, stem: str, md_path: Path, images_dir: Path) -> None
```

Store and mirror the markdown of the PDF *stem* and those images in *images_dir* that are named `<stem>-<n>`.

<a id="interface-log"></a>

**`log`** · `src/lib/content/attachment_materialize.py:20` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-store_library_pdf"></a>

**`store_library_pdf`** · `src/lib/content/attachment_materialize.py:34-38` · function · ×0 files · ×0 uses

```python
def store_library_pdf(assets: AssetStore, name: str, content: bytes) -> Asset
```

Store and mirror the PDF *name*. An extraction of an earlier PDF of this name stays: see `replace_library_pdf`.
