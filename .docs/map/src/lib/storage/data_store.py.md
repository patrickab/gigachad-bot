# `src/lib/storage/data_store.py`

Defines the storage contract for the app's files: what a store must offer, its errors and its key rules.

Chats, projects and documents are addressed by logical keys such as `chat/x.json`, not by disk paths. Code that reads or writes them depends on this contract; code that needs only its byte-level part, as architecture files do, works on the database and on a workspace folder alike.

Provides:
- The full store contract and a smaller byte-level one that a plain directory can meet
- Error types for missing keys, invalid keys, lost write races and names already taken
- A revision (`ABSENT`) that guards a write to a key that must not be stored yet; only the full contract knows it
- Batches of the full contract that also guard deletes by revision, and let a file moved to a new key carry its revision count on
- Key validation that rejects absolute and traversing paths
- Text helpers over a store
- Creating a file only when its key is free, refused with FileExistsError otherwise
- One retry for guarded read-modify-write writers: the operation runs again after each `StorageConflictError`, 10 times at most, then fails with the caller's message

Invariants:
- A batch of writes and deletes with a stale revision writes nothing; in the database any other failure undoes the whole batch too, in a workspace folder it can leave a part written
- Every write replaces a file's metadata, and none given clears it, so metadata never describes older content
- Metadata added later is stored only while the content's hash still matches, and gives no new revision

Facts:
- The backend answers a taken name with 409
- A write or delete without an expected revision is unguarded
- A file created again under a deleted key starts its revisions anew, so an old revision can match it unless the write names the one it continues
- Backslashes count as separators, so Windows-style traversal is caught too
- A directory can be implied by the files below it, without an entry of its own
- Metadata of None means none was stored with the current content, not that the file is missing

## Directory

- [`src/lib/storage/`](../storage.md)

## Imported by

- [`src/backend/routes/assets.py`](../../backend/routes/assets.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../../backend/routes/file_attach.py.md)
- [`src/backend/routes/files.py`](../../backend/routes/files.py.md)
- [`src/backend/routes/fileviewer.py`](../../backend/routes/fileviewer.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/share_links.py`](../../backend/routes/share_links.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/assistant/image_paths.py`](../assistant/image_paths.py.md)
- [`src/lib/assistant/sandbox_files.py`](../assistant/sandbox_files.py.md)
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
| [`StorageNotFoundError`](#interface-StorageNotFoundError) | class | ×19 | ×36 | No file is stored under the key. | `src/lib/storage/data_store.py:48-49` |
| [`validate_key`](#interface-validate_key) | function | ×18 | ×44 | *key* in its normal form, InvalidStorageKey when it is empty, absolute or leaves the storage root. | `src/lib/storage/data_store.py:173-189` |
| [`DataStore`](#interface-DataStore) | class | ×16 | ×53 | One user's files by key. | `src/lib/storage/data_store.py:89-136` |
| [`InvalidStorageKey`](#interface-InvalidStorageKey) | class | ×16 | ×19 | The key is empty, absolute or leaves the storage root. | `src/lib/storage/data_store.py:52-53` |
| [`StorageConflictError`](#interface-StorageConflictError) | class | ×9 | ×14 | A file changed after the caller read the revision it is trying to save. | `src/lib/storage/data_store.py:24-25` |
| [`ABSENT`](#interface-ABSENT) | constant | ×8 | ×14 |  | `src/lib/storage/data_store.py:64` |
| [`Revision`](#interface-Revision) | class | ×6 | ×41 | Names one state of a stored file. Only its store can read the token. | `src/lib/storage/data_store.py:57-60` |
| [`Entry`](#interface-Entry) | class | ×4 | ×18 | A stored file or directory. A directory has neither size, revision nor `modified`, the time of a file's last write. | `src/lib/storage/data_store.py:68-75` |
| [`Meta`](#interface-Meta) | constant | ×4 | ×21 |  | `src/lib/storage/data_store.py:14` |
| [`read_text`](#interface-read_text) | function | ×4 | ×7 |  | `src/lib/storage/data_store.py:139-141` |
| [`retry_on_conflict`](#interface-retry_on_conflict) | function | ×4 | ×4 | Run *operation*, again after each conflict with another writer. | `src/lib/storage/data_store.py:28-41` |
| [`NameTaken`](#interface-NameTaken) | class | ×3 | ×6 | Something else already has the name or key an item was to get. | `src/lib/storage/data_store.py:44-45` |
| [`create_text`](#interface-create_text) | function | ×2 | ×2 | Store a new file at *key*, FileExistsError when the key is taken. | `src/lib/storage/data_store.py:148-150` |
| [`overwrite_text`](#interface-overwrite_text) | function | ×2 | ×3 |  | `src/lib/storage/data_store.py:169-170` |
| [`ByteStore`](#interface-ByteStore) | class | ×1 | ×1 | Files by key, in the database or in a workspace directory. | `src/lib/storage/data_store.py:78-86` |
| [`StorageError`](#interface-StorageError) | class | ×1 | ×1 | The configured persistent storage could not complete an operation. | `src/lib/storage/data_store.py:20-21` |
| [`overwrite_bytes`](#interface-overwrite_bytes) | function | ×1 | ×1 | Replace whatever *key* holds. | `src/lib/storage/data_store.py:160-166` |
| [`read_text_or_none`](#interface-read_text_or_none) | function | ×1 | ×2 |  | `src/lib/storage/data_store.py:153-157` |
| [`write_text`](#interface-write_text) | function | ×1 | ×3 |  | `src/lib/storage/data_store.py:144-145` |
| [`GUARDED_ATTEMPTS`](#interface-GUARDED_ATTEMPTS) | constant | ×0 | ×0 |  | `src/lib/storage/data_store.py:17` |

<a id="interface-StorageNotFoundError"></a>

**`StorageNotFoundError`** · `src/lib/storage/data_store.py:48-49` · class · ×19 files · ×36 uses

```python
class StorageNotFoundError(StorageError, FileNotFoundError)
```

No file is stored under the key.

<a id="interface-validate_key"></a>

**`validate_key`** · `src/lib/storage/data_store.py:173-189` · function · ×18 files · ×44 uses

```python
def validate_key(key: str, *, allow_empty: bool = False) -> str
```

*key* in its normal form, InvalidStorageKey when it is empty, absolute or leaves the storage root.

<a id="interface-DataStore"></a>

**`DataStore`** · `src/lib/storage/data_store.py:89-136` · class · ×16 files · ×53 uses

```python
class DataStore(ByteStore, Protocol)
```

One user's files by key.

- A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is taken
- Every write replaces the file's meta, or clears it when none is given

<a id="interface-InvalidStorageKey"></a>

**`InvalidStorageKey`** · `src/lib/storage/data_store.py:52-53` · class · ×16 files · ×19 uses

```python
class InvalidStorageKey(ValueError)
```

The key is empty, absolute or leaves the storage root.

<a id="interface-StorageConflictError"></a>

**`StorageConflictError`** · `src/lib/storage/data_store.py:24-25` · class · ×9 files · ×14 uses

```python
class StorageConflictError(StorageError)
```

A file changed after the caller read the revision it is trying to save.

<a id="interface-ABSENT"></a>

**`ABSENT`** · `src/lib/storage/data_store.py:64` · constant · ×8 files · ×14 uses

```python
ABSENT
```

<a id="interface-Revision"></a>

**`Revision`** · `src/lib/storage/data_store.py:57-60` · class · ×6 files · ×41 uses

```python
class Revision
```

Names one state of a stored file. Only its store can read the token.

<a id="interface-Entry"></a>

**`Entry`** · `src/lib/storage/data_store.py:68-75` · class · ×4 files · ×18 uses

```python
class Entry
```

A stored file or directory. A directory has neither size, revision nor `modified`, the time of a file's last write.

<a id="interface-Meta"></a>

**`Meta`** · `src/lib/storage/data_store.py:14` · constant · ×4 files · ×21 uses

```python
Meta
```

<a id="interface-read_text"></a>

**`read_text`** · `src/lib/storage/data_store.py:139-141` · function · ×4 files · ×7 uses

```python
def read_text(store: DataStore, key: str) -> tuple[str, Revision]
```

<a id="interface-retry_on_conflict"></a>

**`retry_on_conflict`** · `src/lib/storage/data_store.py:28-41` · function · ×4 files · ×4 uses

```python
def retry_on_conflict[Result](
    operation: Callable[[], Result], give_up_message: str, *, on_conflict: Callable[[], None] | None = None,
) -> Result
```

Run *operation*, again after each conflict with another writer.

StorageConflictError with *give_up_message* once that keeps happening. *on_conflict* runs after every conflict.

<a id="interface-NameTaken"></a>

**`NameTaken`** · `src/lib/storage/data_store.py:44-45` · class · ×3 files · ×6 uses

```python
class NameTaken(StorageError)
```

Something else already has the name or key an item was to get.

<a id="interface-create_text"></a>

**`create_text`** · `src/lib/storage/data_store.py:148-150` · function · ×2 files · ×2 uses

```python
def create_text(store: DataStore, key: str, content: str) -> Revision
```

Store a new file at *key*, FileExistsError when the key is taken.

<a id="interface-overwrite_text"></a>

**`overwrite_text`** · `src/lib/storage/data_store.py:169-170` · function · ×2 files · ×3 uses

```python
def overwrite_text(store: DataStore, key: str, content: str) -> Revision
```

<a id="interface-ByteStore"></a>

**`ByteStore`** · `src/lib/storage/data_store.py:78-86` · class · ×1 files · ×1 uses

```python
class ByteStore(Protocol)
```

Files by key, in the database or in a workspace directory.

<a id="interface-StorageError"></a>

**`StorageError`** · `src/lib/storage/data_store.py:20-21` · class · ×1 files · ×1 uses

```python
class StorageError(RuntimeError)
```

The configured persistent storage could not complete an operation.

<a id="interface-overwrite_bytes"></a>

**`overwrite_bytes`** · `src/lib/storage/data_store.py:160-166` · function · ×1 files · ×1 uses

```python
def overwrite_bytes(store: DataStore, key: str, content: bytes) -> Revision
```

Replace whatever *key* holds.

StorageConflictError when an existing file changes meanwhile; one created meanwhile is overwritten.

<a id="interface-read_text_or_none"></a>

**`read_text_or_none`** · `src/lib/storage/data_store.py:153-157` · function · ×1 files · ×2 uses

```python
def read_text_or_none(store: DataStore, key: str) -> str | None
```

<a id="interface-write_text"></a>

**`write_text`** · `src/lib/storage/data_store.py:144-145` · function · ×1 files · ×3 uses

```python
def write_text(store: DataStore, key: str, content: str, *, expected: Revision | None = None) -> Revision
```

<a id="interface-GUARDED_ATTEMPTS"></a>

**`GUARDED_ATTEMPTS`** · `src/lib/storage/data_store.py:17` · constant · ×0 files · ×0 uses

```python
GUARDED_ATTEMPTS
```
