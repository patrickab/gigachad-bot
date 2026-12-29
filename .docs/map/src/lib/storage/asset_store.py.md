# `src/lib/storage/asset_store.py`

Stores each user's binary files, such as uploads, PDFs and drawings, in PostgreSQL under a logical path.

Consumes:
- A `UserScope` for the user's database connection and the change record
- The `assets` table, unique per user and logical path

Provides:
- `AssetStore`: write, read, stat, partial read, list by folder prefix and delete of one user's assets
- `mirror`: writes a PDF or MinerU (PDF extraction) asset to disk, mode 0600
- `StorageNotFoundError` for reading a path that is not stored

Invariants:
- A write, and a delete that removed something, records its change in the same transaction

Facts:
- Writing to a taken path replaces content and kind and raises the version, also for equal content
- Deleting a missing path does nothing
- `mirror` refuses other kinds and an asset read without content, and must not run inside a database transaction as it waits for the disk
- Content is read with binary results, so bytea is not sent as hex text

## Directory

- [`src/lib/storage/`](../storage.md)

## Imports

- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)
- [`src/lib/foundation/mime.py`](../foundation/mime.py.md)
- [`src/lib/storage/changes.py`](changes.py.md)
- [`src/lib/storage/data_store.py`](data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/backend/routes/assets.py`](../../backend/routes/assets.py.md)
- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../../backend/routes/file_attach.py.md)
- [`src/backend/routes/files.py`](../../backend/routes/files.py.md)
- [`src/backend/routes/fileviewer.py`](../../backend/routes/fileviewer.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/assistant/image_paths.py`](../assistant/image_paths.py.md)
- [`src/lib/assistant/sandbox_files.py`](../assistant/sandbox_files.py.md)
- [`src/lib/content/attachment_materialize.py`](../content/attachment_materialize.py.md)
- [`src/lib/content/attachments.py`](../content/attachments.py.md)
- [`src/lib/content/document_service.py`](../content/document_service.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)
- [`src/lib/content/share_links.py`](../content/share_links.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssetStore`](#interface-AssetStore) | class | ×16 | ×63 | One user's binary assets. | `src/lib/storage/asset_store.py:45-173` |
| [`Asset`](#interface-Asset) | class | ×5 | ×11 |  | `src/lib/storage/asset_store.py:34-42` |
| [`ASSET_KINDS`](#interface-ASSET_KINDS) | constant | ×0 | ×0 |  | `src/lib/storage/asset_store.py:21` |

<a id="interface-AssetStore"></a>

**`AssetStore`** · `src/lib/storage/asset_store.py:45-173` · class · ×16 files · ×63 uses

```python
class AssetStore
```

One user's binary assets.

<a id="interface-Asset"></a>

**`Asset`** · `src/lib/storage/asset_store.py:34-42` · class · ×5 files · ×11 uses

```python
class Asset
```

<a id="interface-ASSET_KINDS"></a>

**`ASSET_KINDS`** · `src/lib/storage/asset_store.py:21` · constant · ×0 files · ×0 uses

```python
ASSET_KINDS
```
