# `src/lib/attachment_materialize.py`

Keeps each user's shared PDF library: the PDFs, their extracted markdown and images, and the Nextcloud copy.

Turning a PDF into markdown with MinerU is slow, so the result is stored once per user and shared by every chat and document that uses the PDF. When nothing is stored yet, a background extraction is queued. This is the one place that writes the library's PDF and MinerU folders.

Consumes:
- The user's asset store, the authority for the library
- The background extraction queue, which hands back a markdown file and an images folder
- The Nextcloud documents folder for the copies

Provides:
- Cached markdown for a PDF, or a queued extraction that reports it once done
- Replacing a changed PDF together with dropping its old markdown and images
- Images missing from the database restored from their Nextcloud copy

Invariants:
- A PDF's filename is its identity: storing the same name overwrites it
- A finished extraction is thrown away when the library PDF changed meanwhile

Facts:
- Storing a PDF directly leaves its cached markdown in place, so changed content under a known name keeps the old extraction; only the sync path drops it
- A failed Nextcloud copy is logged, never raised, because the database row counts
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
- [`src/lib/attachments.py`](attachments.py.md)
- [`src/lib/document_service.py`](document_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sync_library_pdf`](#interface-sync_library_pdf) | function | ×2 | ×2 | Make the library copy of the PDF *name* equal *content*, dropping its cached extraction when it changed, so the next… | `src/lib/attachment_materialize.py:53-60` |
| [`OnMarkdown`](#interface-OnMarkdown) | constant | ×1 | ×1 |  | `src/lib/attachment_materialize.py:24` |
| [`cached_markdown`](#interface-cached_markdown) | function | ×1 | ×1 | This user's cached MinerU markdown for the PDF *name*, or None when it is not extracted yet. | `src/lib/attachment_materialize.py:108-113` |
| [`materialize`](#interface-materialize) | function | ×1 | ×3 | This user's cached MinerU markdown for the PDF *name*, or None on a cache miss. | `src/lib/attachment_materialize.py:116-128` |
| [`restore_library_image`](#interface-restore_library_image) | function | ×1 | ×1 | Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy. | `src/lib/attachment_materialize.py:75-92` |
| [`store_library_output`](#interface-store_library_output) | function | ×1 | ×1 | Persist a completed MinerU parse into this user's shared library cache. | `src/lib/attachment_materialize.py:63-72` |
| [`store_library_pdf`](#interface-store_library_pdf) | function | ×1 | ×1 | Store (or refresh) a PDF in the shared per-user library and mirror it. | `src/lib/attachment_materialize.py:38-44` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/attachment_materialize.py:21` |

<a id="interface-sync_library_pdf"></a>

**`sync_library_pdf`** · `src/lib/attachment_materialize.py:53-60` · function · ×2 files · ×2 uses

```python
def sync_library_pdf(assets: AssetStore, name: str, content: bytes) -> None
```

Make the library copy of the PDF *name* equal *content*, dropping its cached extraction when it changed, so the next `materialize` re-extracts.

<a id="interface-OnMarkdown"></a>

**`OnMarkdown`** · `src/lib/attachment_materialize.py:24` · constant · ×1 files · ×1 uses

```python
OnMarkdown
```

<a id="interface-cached_markdown"></a>

**`cached_markdown`** · `src/lib/attachment_materialize.py:108-113` · function · ×1 files · ×1 uses

```python
def cached_markdown(assets: AssetStore, name: str) -> str | None
```

This user's cached MinerU markdown for the PDF *name*, or None when it is not extracted yet.

<a id="interface-materialize"></a>

**`materialize`** · `src/lib/attachment_materialize.py:116-128` · function · ×1 files · ×3 uses

```python
def materialize(name: str, content: bytes, assets: AssetStore, *, enqueue_on_miss: bool = True, on_markdown: OnMarkdown | None = None) -> str | None
```

This user's cached MinerU markdown for the PDF *name*, or None on a cache miss.

- A miss queues background extraction unless *enqueue_on_miss* is False (for callers that parse synchronously)
- *on_markdown* receives the markdown once it is cached: now on a hit, after the background extraction otherwise
- *content* is all extraction needs

<a id="interface-restore_library_image"></a>

**`restore_library_image`** · `src/lib/attachment_materialize.py:75-92` · function · ×1 files · ×1 uses

```python
def restore_library_image(assets: AssetStore, logical_path: str) -> Asset | None
```

Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy.

- Looks at the mirror layout `Mineru/images/<stem>/<name>`, then the flat `Mineru/images/<name>` older extractions wrote
- Lets a migrated database fill images it lacks on first open, without moving folders

<a id="interface-store_library_output"></a>

**`store_library_output`** · `src/lib/attachment_materialize.py:63-72` · function · ×1 files · ×1 uses

```python
def store_library_output(assets: AssetStore, stem: str, md_path: Path, images_dir: Path) -> None
```

Persist a completed MinerU parse into this user's shared library cache.

<a id="interface-store_library_pdf"></a>

**`store_library_pdf`** · `src/lib/attachment_materialize.py:38-44` · function · ×1 files · ×1 uses

```python
def store_library_pdf(assets: AssetStore, name: str, content: bytes) -> Asset
```

Store (or refresh) a PDF in the shared per-user library and mirror it.

The filename is the document's identity, so re-storing a name overwrites it.

<a id="interface-log"></a>

**`log`** · `src/lib/attachment_materialize.py:21` · constant · ×0 files · ×0 uses

```python
log
```
