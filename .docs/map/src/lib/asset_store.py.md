# `src/lib/asset_store.py`

Stores one user's binary files (uploads, PDFs, drawings, parsed output) in PostgreSQL.

The binary counterpart of the text document store. Files are addressed by a logical path, and every write or delete is entered in the user's change log so other devices follow. PDFs and their parsed output can also be copied to a folder on disk.

Consumes:
- The `assets` table with one row per user and logical path
- A `UserScope` for the connection pool, the user and the change log

Provides:
- Metadata-only lookups and lists, and byte ranges sliced in the database, without loading whole files
- An atomic copy to disk, for PDF and MinerU assets only

Invariants:
- An instance is scoped to one user for good: no operation takes a user id
- A row change and its change-log entry commit in one transaction
- Every logical path passes key validation

Facts:
- Never mirror inside a database transaction: it opens a connection of its own when the asset came without its content, and then blocks on disk
- Writes have no revision check: the last writer wins and the version goes up
- Listing a prefix has directory semantics: `notes` never matches `notes-old/a.md`
- Mirrored files get mode 0600

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/atomic_write.py`](atomic_write.py.md)
- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/mime.py`](mime.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../scripts/compact_stored_data.py.md)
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
- [`src/lib/workbench/chats.py`](workbench/chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssetStore`](#interface-AssetStore) | class | ×17 | ×62 | A binary asset store permanently scoped to one authenticated user. | `src/lib/asset_store.py:51-186` |
| [`Asset`](#interface-Asset) | class | ×5 | ×11 |  | `src/lib/asset_store.py:40-48` |
| [`ASSET_KINDS`](#interface-ASSET_KINDS) | constant | ×0 | ×0 |  | `src/lib/asset_store.py:27` |

<a id="interface-AssetStore"></a>

**`AssetStore`** · `src/lib/asset_store.py:51-186` · class · ×17 files · ×62 uses

```python
class AssetStore
```

A binary asset store permanently scoped to one authenticated user.

<a id="interface-Asset"></a>

**`Asset`** · `src/lib/asset_store.py:40-48` · class · ×5 files · ×11 uses

```python
class Asset
```

<a id="interface-ASSET_KINDS"></a>

**`ASSET_KINDS`** · `src/lib/asset_store.py:27` · constant · ×0 files · ×0 uses

```python
ASSET_KINDS
```
