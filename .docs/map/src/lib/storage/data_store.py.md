# `src/lib/storage/data_store.py`

Defines the storage contract for the app's files: what a store must offer, its errors and its key rules.

Chats, projects and documents are addressed by logical keys such as `chat/x.json`, not by disk paths. Code that reads or writes them depends on this contract; code that needs only its byte-level part, as architecture files do, works on the database and on a workspace folder alike.

Provides:
- The full store contract and a smaller byte-level one that a plain directory can meet
- Error types for missing keys, invalid keys and lost write races
- A revision (`ABSENT`) that guards a write to a key that must not be stored yet; only the full contract knows it
- Batches of the full contract that also guard deletes by revision, and let a file moved to a new key carry its revision count on
- Key validation that rejects absolute and traversing paths
- Text helpers over a store
- Creating a file only when its key is free, refused with FileExistsError otherwise

Invariants:
- A batch of writes and deletes with a stale revision writes nothing; in the database any other failure undoes the whole batch too, in a workspace folder it can leave a part written
- Every write replaces a file's metadata, and none given clears it, so metadata never describes older content
- Metadata added later is stored only while the content's hash still matches, and gives no new revision

Facts:
- A write or delete without an expected revision is unguarded
- A file created again under a deleted key starts its revisions anew, so an old revision can match it unless the write names the one it continues
- Backslashes count as separators, so Windows-style traversal is caught too
- A directory can be implied by the files below it, without an entry of its own
- Metadata of None means none was stored with the current content, not that the file is missing

## Directory

- [`src/lib/storage/`](../storage.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/assets.py`](../../backend/routes/assets.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../../backend/routes/file_attach.py.md)
- [`src/backend/routes/files.py`](../../backend/routes/files.py.md)
- [`src/backend/routes/fileviewer.py`](../../backend/routes/fileviewer.py.md)
- [`src/backend/routes/histories.py`](../../backend/routes/histories.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/projects.py`](../../backend/routes/projects.py.md)
- [`src/backend/routes/share_links.py`](../../backend/routes/share_links.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/assistant/image_paths.py`](../assistant/image_paths.py.md)
- [`src/lib/assistant/sandbox_service.py`](../assistant/sandbox_service.py.md)
- [`src/lib/content/architecture_service.py`](../content/architecture_service.py.md)
- [`src/lib/content/architecture_workspace.py`](../content/architecture_workspace.py.md)
- [`src/lib/content/attachment_materialize.py`](../content/attachment_materialize.py.md)
- [`src/lib/content/attachments.py`](../content/attachments.py.md)
- [`src/lib/content/canvas_store.py`](../content/canvas_store.py.md)
- [`src/lib/content/chat_store.py`](../content/chat_store.py.md)
- [`src/lib/content/document_library.py`](../content/document_library.py.md)
- [`src/lib/content/document_service.py`](../content/document_service.py.md)
- [`src/lib/content/project_rename.py`](../content/project_rename.py.md)
- [`src/lib/content/project_store.py`](../content/project_store.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)
- [`src/lib/content/sandbox_store.py`](../content/sandbox_store.py.md)
- [`src/lib/content/workbench_links.py`](../content/workbench_links.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)
- [`src/lib/model_access/model_provider_store.py`](../model_access/model_provider_store.py.md)
- [`src/lib/model_access/prompt_store.py`](../model_access/prompt_store.py.md)
- [`src/lib/storage/asset_store.py`](asset_store.py.md)
- [`src/lib/storage/json_docs.py`](json_docs.py.md)
- [`src/lib/storage/postgres_data_store.py`](postgres_data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](storage_namespace.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StorageNotFoundError`](#interface-StorageNotFoundError) | class | ×20 | ×41 | A requested storage key does not exist. | `src/lib/storage/data_store.py:29-30` |
| [`validate_key`](#interface-validate_key) | function | ×18 | ×44 | Normalize a logical key and reject paths outside the storage root. | `src/lib/storage/data_store.py:147-164` |
| [`DataStore`](#interface-DataStore) | class | ×17 | ×54 | Key-addressed byte store. A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is… | `src/lib/storage/data_store.py:68-112` |
| [`InvalidStorageKey`](#interface-InvalidStorageKey) | class | ×16 | ×19 | A caller supplied an absolute or traversal-containing storage key. | `src/lib/storage/data_store.py:33-34` |
| [`StorageConflictError`](#interface-StorageConflictError) | class | ×15 | ×32 | A file changed after the caller read the revision it is trying to save. | `src/lib/storage/data_store.py:25-26` |
| [`ABSENT`](#interface-ABSENT) | constant | ×6 | ×10 |  | `src/lib/storage/data_store.py:45` |
| [`Revision`](#interface-Revision) | class | ×6 | ×41 | Opaque content revision; a digest of the stored bytes. | `src/lib/storage/data_store.py:38-41` |
| [`Meta`](#interface-Meta) | constant | ×5 | ×21 |  | `src/lib/storage/data_store.py:18` |
| [`Entry`](#interface-Entry) | class | ×4 | ×18 | Listing item. `size` and `revision` are None for directories, `modified` (last write) is set for files where it is… | `src/lib/storage/data_store.py:49-55` |
| [`read_text`](#interface-read_text) | function | ×4 | ×7 |  | `src/lib/storage/data_store.py:115-117` |
| [`create_text`](#interface-create_text) | function | ×2 | ×2 | Store new text at *key*, raising FileExistsError when the key is taken. | `src/lib/storage/data_store.py:124-126` |
| [`overwrite_text`](#interface-overwrite_text) | function | ×2 | ×3 |  | `src/lib/storage/data_store.py:143-144` |
| [`ByteStore`](#interface-ByteStore) | class | ×1 | ×1 | The key-addressed byte operations shared by the database store and a workspace directory. | `src/lib/storage/data_store.py:58-65` |
| [`StorageError`](#interface-StorageError) | class | ×1 | ×1 | The configured persistent storage could not complete an operation. | `src/lib/storage/data_store.py:21-22` |
| [`overwrite_bytes`](#interface-overwrite_bytes) | function | ×1 | ×1 | Write *content* over the current value of *key*, guarded by the revision read just before. | `src/lib/storage/data_store.py:137-140` |
| [`read_text_or`](#interface-read_text_or) | function | ×1 | ×2 | Text stored at *key*, or *default* when the key does not exist. | `src/lib/storage/data_store.py:129-134` |
| [`write_text`](#interface-write_text) | function | ×1 | ×3 |  | `src/lib/storage/data_store.py:120-121` |

<a id="interface-StorageNotFoundError"></a>

**`StorageNotFoundError`** · `src/lib/storage/data_store.py:29-30` · class · ×20 files · ×41 uses

```python
class StorageNotFoundError(StorageError, FileNotFoundError)
```

A requested storage key does not exist.

<a id="interface-validate_key"></a>

**`validate_key`** · `src/lib/storage/data_store.py:147-164` · function · ×18 files · ×44 uses

```python
def validate_key(key: str, *, allow_empty: bool = False) -> str
```

Normalize a logical key and reject paths outside the storage root.

<a id="interface-DataStore"></a>

**`DataStore`** · `src/lib/storage/data_store.py:68-112` · class · ×17 files · ×54 uses

```python
class DataStore(ByteStore, Protocol)
```

Key-addressed byte store. A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is taken.

<a id="interface-InvalidStorageKey"></a>

**`InvalidStorageKey`** · `src/lib/storage/data_store.py:33-34` · class · ×16 files · ×19 uses

```python
class InvalidStorageKey(ValueError)
```

A caller supplied an absolute or traversal-containing storage key.

<a id="interface-StorageConflictError"></a>

**`StorageConflictError`** · `src/lib/storage/data_store.py:25-26` · class · ×15 files · ×32 uses

```python
class StorageConflictError(StorageError)
```

A file changed after the caller read the revision it is trying to save.

<a id="interface-ABSENT"></a>

**`ABSENT`** · `src/lib/storage/data_store.py:45` · constant · ×6 files · ×10 uses

```python
ABSENT
```

<a id="interface-Revision"></a>

**`Revision`** · `src/lib/storage/data_store.py:38-41` · class · ×6 files · ×41 uses

```python
class Revision
```

Opaque content revision; a digest of the stored bytes.

<a id="interface-Meta"></a>

**`Meta`** · `src/lib/storage/data_store.py:18` · constant · ×5 files · ×21 uses

```python
Meta
```

<a id="interface-Entry"></a>

**`Entry`** · `src/lib/storage/data_store.py:49-55` · class · ×4 files · ×18 uses

```python
class Entry
```

Listing item. `size` and `revision` are None for directories, `modified` (last write) is set for files where it is known.

<a id="interface-read_text"></a>

**`read_text`** · `src/lib/storage/data_store.py:115-117` · function · ×4 files · ×7 uses

```python
def read_text(store: DataStore, key: str) -> tuple[str, Revision]
```

<a id="interface-create_text"></a>

**`create_text`** · `src/lib/storage/data_store.py:124-126` · function · ×2 files · ×2 uses

```python
def create_text(store: DataStore, key: str, content: str) -> Revision
```

Store new text at *key*, raising FileExistsError when the key is taken.

<a id="interface-overwrite_text"></a>

**`overwrite_text`** · `src/lib/storage/data_store.py:143-144` · function · ×2 files · ×3 uses

```python
def overwrite_text(store: DataStore, key: str, content: str) -> Revision
```

<a id="interface-ByteStore"></a>

**`ByteStore`** · `src/lib/storage/data_store.py:58-65` · class · ×1 files · ×1 uses

```python
class ByteStore(Protocol)
```

The key-addressed byte operations shared by the database store and a workspace directory.

<a id="interface-StorageError"></a>

**`StorageError`** · `src/lib/storage/data_store.py:21-22` · class · ×1 files · ×1 uses

```python
class StorageError(RuntimeError)
```

The configured persistent storage could not complete an operation.

<a id="interface-overwrite_bytes"></a>

**`overwrite_bytes`** · `src/lib/storage/data_store.py:137-140` · function · ×1 files · ×1 uses

```python
def overwrite_bytes(store: DataStore, key: str, content: bytes) -> Revision
```

Write *content* over the current value of *key*, guarded by the revision read just before.

<a id="interface-read_text_or"></a>

**`read_text_or`** · `src/lib/storage/data_store.py:129-134` · function · ×1 files · ×2 uses

```python
def read_text_or(store: DataStore, key: str, default: str | None = None) -> str | None
```

Text stored at *key*, or *default* when the key does not exist.

<a id="interface-write_text"></a>

**`write_text`** · `src/lib/storage/data_store.py:120-121` · function · ×1 files · ×3 uses

```python
def write_text(store: DataStore, key: str, content: str, *, expected: Revision | None = None) -> Revision
```
