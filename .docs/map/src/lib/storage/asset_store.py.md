# `src/lib/storage/asset_store.py`

PostgreSQL storage for binary application state (uploads, PDFs, drawings).

## Directory

- [`src/lib/storage/`](../storage.md)

## Imports

- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)
- [`src/lib/foundation/mime.py`](../foundation/mime.py.md)
- [`src/lib/storage/changes.py`](changes.py.md)
- [`src/lib/storage/data_store.py`](data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/assets.py`](../../backend/routes/assets.py.md)
- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../../backend/routes/file_attach.py.md)
- [`src/backend/routes/files.py`](../../backend/routes/files.py.md)
- [`src/backend/routes/fileviewer.py`](../../backend/routes/fileviewer.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/assistant/image_paths.py`](../assistant/image_paths.py.md)
- [`src/lib/assistant/sandbox_service.py`](../assistant/sandbox_service.py.md)
- [`src/lib/content/attachment_materialize.py`](../content/attachment_materialize.py.md)
- [`src/lib/content/attachments.py`](../content/attachments.py.md)
- [`src/lib/content/document_service.py`](../content/document_service.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)
- [`src/lib/content/share_links.py`](../content/share_links.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssetStore`](#interface-AssetStore) | class | ×17 | ×62 | A binary asset store permanently scoped to one authenticated user. | `src/lib/storage/asset_store.py:51-186` |
| [`Asset`](#interface-Asset) | class | ×5 | ×11 |  | `src/lib/storage/asset_store.py:40-48` |
| [`ASSET_KINDS`](#interface-ASSET_KINDS) | constant | ×0 | ×0 |  | `src/lib/storage/asset_store.py:27` |

<a id="interface-AssetStore"></a>

**`AssetStore`** · `src/lib/storage/asset_store.py:51-186` · class · ×17 files · ×62 uses

```python
class AssetStore
```

A binary asset store permanently scoped to one authenticated user.

<a id="interface-Asset"></a>

**`Asset`** · `src/lib/storage/asset_store.py:40-48` · class · ×5 files · ×11 uses

```python
class Asset
```

<a id="interface-ASSET_KINDS"></a>

**`ASSET_KINDS`** · `src/lib/storage/asset_store.py:27` · constant · ×0 files · ×0 uses

```python
ASSET_KINDS
```
