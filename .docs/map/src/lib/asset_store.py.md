# `src/lib/asset_store.py`

PostgreSQL storage for binary application state (uploads, PDFs, drawings).

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/atomic_write.py`](atomic_write.py.md)
- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/mime.py`](mime.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/backend/routes/assets.py`](../backend/routes/assets.py.md)
- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../backend/routes/file_attach.py.md)
- [`src/backend/routes/files.py`](../backend/routes/files.py.md)
- [`src/backend/routes/fileviewer.py`](../backend/routes/fileviewer.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/attachment_materialize.py`](attachment_materialize.py.md)
- [`src/lib/attachments.py`](attachments.py.md)
- [`src/lib/document_service.py`](document_service.py.md)
- [`src/lib/image_paths.py`](image_paths.py.md)
- [`src/lib/references.py`](references.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)
- [`src/lib/share_links.py`](share_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssetStore`](#interface-AssetStore) | class | ×15 | ×53 | A binary asset store permanently scoped to one authenticated user. | `src/lib/asset_store.py:51-186` |
| [`Asset`](#interface-Asset) | class | ×5 | ×10 |  | `src/lib/asset_store.py:40-48` |
| [`ASSET_KINDS`](#interface-ASSET_KINDS) | constant | ×0 | ×0 |  | `src/lib/asset_store.py:27` |

<a id="interface-AssetStore"></a>

**`AssetStore`** · `src/lib/asset_store.py:51-186` · class · ×15 files · ×53 uses

```python
class AssetStore
```

A binary asset store permanently scoped to one authenticated user.

<a id="interface-Asset"></a>

**`Asset`** · `src/lib/asset_store.py:40-48` · class · ×5 files · ×10 uses

```python
class Asset
```

<a id="interface-ASSET_KINDS"></a>

**`ASSET_KINDS`** · `src/lib/asset_store.py:27` · constant · ×0 files · ×0 uses

```python
ASSET_KINDS
```
