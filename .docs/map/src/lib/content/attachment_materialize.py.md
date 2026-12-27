# `src/lib/content/attachment_materialize.py`

Keeps each user's library of attached PDFs and their extracted markdown and images.

Consumes:
- The asset store and the MinerU extraction queue
- The mirror folder under Documents

Provides:
- Store or replace a library PDF, dropping its extraction when the bytes change
- Cached markdown, or a queued extraction on a miss

Facts:
- The mirror under Documents is read back in one case: restoring a MinerU image the database lacks
- The check that the PDF is unchanged and the storing of its parse are not atomic, so a concurrent replace can leave old text beside the new PDF

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/content/extract_queue.py`](extract_queue.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`src/backend/routes/assets.py`](../../backend/routes/assets.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/content/attachments.py`](attachments.py.md)
- [`src/lib/content/document_service.py`](document_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sync_library_pdf`](#interface-sync_library_pdf) | function | ×3 | ×5 | `replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*. | `src/lib/content/attachment_materialize.py:58-63` |
| [`OnMarkdown`](#interface-OnMarkdown) | constant | ×1 | ×1 |  | `src/lib/content/attachment_materialize.py:24` |
| [`cached_markdown`](#interface-cached_markdown) | function | ×1 | ×1 | This user's cached MinerU markdown for the PDF *name*, or None when it is not extracted yet. | `src/lib/content/attachment_materialize.py:146-151` |
| [`is_library_pdf`](#interface-is_library_pdf) | function | ×1 | ×2 | Whether the library's extraction of *name* belongs to *content*: its PDF is the same file, or was never stored. | `src/lib/content/attachment_materialize.py:53-55` |
| [`materialize`](#interface-materialize) | function | ×1 | ×3 | This user's cached MinerU markdown for the PDF *name*, or None on a cache miss. | `src/lib/content/attachment_materialize.py:154-171` |
| [`replace_library_pdf`](#interface-replace_library_pdf) | function | ×1 | ×1 | Store and mirror the PDF *name*, dropping its cached extraction when *content* changed. | `src/lib/content/attachment_materialize.py:66-78` |
| [`restore_library_image`](#interface-restore_library_image) | function | ×1 | ×1 | Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy. | `src/lib/content/attachment_materialize.py:100-117` |
| [`store_library_output`](#interface-store_library_output) | function | ×1 | ×1 | Persist a completed MinerU parse into this user's shared library cache. | `src/lib/content/attachment_materialize.py:88-97` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/content/attachment_materialize.py:21` |
| [`store_library_pdf`](#interface-store_library_pdf) | function | ×0 | ×0 | Store (or refresh) a PDF in the shared per-user library and mirror it. | `src/lib/content/attachment_materialize.py:38-44` |

<a id="interface-sync_library_pdf"></a>

**`sync_library_pdf`** · `src/lib/content/attachment_materialize.py:58-63` · function · ×3 files · ×5 uses

```python
def sync_library_pdf(assets: AssetStore, name: str, content: bytes) -> str
```

`replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*.

<a id="interface-OnMarkdown"></a>

**`OnMarkdown`** · `src/lib/content/attachment_materialize.py:24` · constant · ×1 files · ×1 uses

```python
OnMarkdown
```

<a id="interface-cached_markdown"></a>

**`cached_markdown`** · `src/lib/content/attachment_materialize.py:146-151` · function · ×1 files · ×1 uses

```python
def cached_markdown(assets: AssetStore, name: str) -> str | None
```

This user's cached MinerU markdown for the PDF *name*, or None when it is not extracted yet.

<a id="interface-is_library_pdf"></a>

**`is_library_pdf`** · `src/lib/content/attachment_materialize.py:53-55` · function · ×1 files · ×2 uses

```python
def is_library_pdf(assets: AssetStore, name: str, content: bytes) -> bool
```

Whether the library's extraction of *name* belongs to *content*: its PDF is the same file, or was never stored.

<a id="interface-materialize"></a>

**`materialize`** · `src/lib/content/attachment_materialize.py:154-171` · function · ×1 files · ×3 uses

```python
def materialize(
    name: str, sha256: str, assets: AssetStore, *, enqueue_on_miss: bool = True, on_markdown: OnMarkdown | None = None
) -> str | None
```

This user's cached MinerU markdown for the PDF *name*, or None on a cache miss.

- A miss queues background extraction unless *enqueue_on_miss* is False (for callers that parse synchronously)
  or these bytes failed recently (`extract_queue.current_failure`)
- *on_markdown* receives the markdown once it is cached: now on a hit, after the background extraction otherwise
- Extraction reads the library copy when its turn comes, so the caller stores it first; *sha256* is that copy's hash

<a id="interface-replace_library_pdf"></a>

**`replace_library_pdf`** · `src/lib/content/attachment_materialize.py:66-78` · function · ×1 files · ×1 uses

```python
def replace_library_pdf(assets: AssetStore, name: str, content: bytes) -> None
```

Store and mirror the PDF *name*, dropping its cached extraction when *content* changed.

- The next `materialize` then extracts it again
- The extraction goes first: an interruption costs a new extraction, never leaves old text beside the new PDF
- And once more afterwards: a parse of the old PDF may have stored its text until the new one was in place

<a id="interface-restore_library_image"></a>

**`restore_library_image`** · `src/lib/content/attachment_materialize.py:100-117` · function · ×1 files · ×1 uses

```python
def restore_library_image(assets: AssetStore, logical_path: str) -> Asset | None
```

Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy.

- Looks at the mirror layout `Mineru/images/<stem>/<name>`, then the flat `Mineru/images/<name>` older extractions wrote
- Lets a migrated database fill images it lacks on first open, without moving folders

<a id="interface-store_library_output"></a>

**`store_library_output`** · `src/lib/content/attachment_materialize.py:88-97` · function · ×1 files · ×1 uses

```python
def store_library_output(assets: AssetStore, stem: str, md_path: Path, images_dir: Path) -> None
```

Persist a completed MinerU parse into this user's shared library cache.

<a id="interface-log"></a>

**`log`** · `src/lib/content/attachment_materialize.py:21` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-store_library_pdf"></a>

**`store_library_pdf`** · `src/lib/content/attachment_materialize.py:38-44` · function · ×0 files · ×0 uses

```python
def store_library_pdf(assets: AssetStore, name: str, content: bytes) -> Asset
```

Store (or refresh) a PDF in the shared per-user library and mirror it.

The filename is the document's identity, so re-storing a name overwrites it.
