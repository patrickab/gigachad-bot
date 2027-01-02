# `src/lib/storage`

Keeps the users' data in PostgreSQL: documents, binary assets, settings, identities, changes and the schema.

The backend and the other packages of the backend's library reach the database through this package, so how content is stored has one home. It builds only on the foundation package.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`__init__.py`](storage/__init__.py.md)                       | Empty file that makes the data storage folder a Python package. |
| [`asset_store.py`](storage/asset_store.py.md)                 | Stores each user's binary files, such as uploads, PDFs and drawings, in PostgreSQL under a logical path. |
| [`changes.py`](storage/changes.py.md)                         | Records what changed in each user's data, so that the user's other devices can catch up. |
| [`data_store.py`](storage/data_store.py.md)                   | Defines the storage contract for the app's files: what a store must offer, its errors and its key rules. |
| [`database_copy.py`](storage/database_copy.py.md)             | Copies a PostgreSQL database under a new name on the same server, for previews that work on real data. |
| [`db_schema.py`](storage/db_schema.py.md)                     | Creates and upgrades the PostgreSQL schema by applying numbered SQL files, each exactly once. |
| [`identity_store.py`](storage/identity_store.py.md)           | Maps a trusted login name to its database user and keeps track of the user's devices, one per loaded page of the app. |
| [`json_docs.py`](storage/json_docs.py.md)                     | Reads and writes JSON documents by storage key, with metadata kept beside them. |
| [`postgres_data_store.py`](storage/postgres_data_store.py.md) | Keeps a user's documents as rows in PostgreSQL, behind the app's storage interface. |
| [`postgres_pool.py`](storage/postgres_pool.py.md)             | Provides the process's shared PostgreSQL connections, records slow statements and listens for notifications. |
| [`pyproject.toml`](storage/pyproject.toml.md)                 | Manifest declaring the dependencies of the backend's data storage package. |
| [`storage_namespace.py`](storage/storage_namespace.py.md)     | Defines where each kind of content is stored: the key scheme for chats, projects, attachments, PDFs and more. |
| [`user_settings.py`](storage/user_settings.py.md)             | Defines and stores the settings that follow a user to every device, such as theme, last model and enabled tools. |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/foundation/`](foundation.md)

## Imported by

- [`factory/`](../../factory.md)
- [`perf/`](../../perf.md)
- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/assistant/`](assistant.md)
- [`src/lib/content/`](content.md)
- [`src/lib/host_files/`](host_files.md)
- [`src/lib/machine_sync/`](machine_sync.md)
- [`src/lib/model_access/`](model_access.md)
- [`src/lib/previews/`](previews.md)
- [`src/lib/threads/`](threads.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssetStore`](storage/asset_store.py.md#interface-AssetStore) | class | ×16 | ×63 | One user's binary assets. | `src/lib/storage/asset_store.py:45-173` |
| [`StorageNotFoundError`](storage/data_store.py.md#interface-StorageNotFoundError) | class | ×16 | ×30 | No file is stored under the key. | `src/lib/storage/data_store.py:48-49` |
| [`get_postgres_pool`](storage/postgres_pool.py.md#interface-get_postgres_pool) | function | ×16 | ×64 |  | `src/lib/storage/postgres_pool.py:105-118` |
| [`DataStore`](storage/data_store.py.md#interface-DataStore) | class | ×15 | ×52 | One user's files by key. | `src/lib/storage/data_store.py:89-136` |
| [`InvalidStorageKey`](storage/data_store.py.md#interface-InvalidStorageKey) | class | ×15 | ×18 | The key is empty, absolute or leaves the storage root. | `src/lib/storage/data_store.py:52-53` |
| [`validate_key`](storage/data_store.py.md#interface-validate_key) | function | ×15 | ×20 | *key* in its normal form, InvalidStorageKey when it is empty, absolute or leaves the storage root. | `src/lib/storage/data_store.py:173-189` |
| [`UserScope`](storage/changes.py.md#interface-UserScope) | class | ×11 | ×36 | The user, and the device (one loaded page) they act from, that database access is limited to. | `src/lib/storage/changes.py:28-69` |
| [`StorageConflictError`](storage/data_store.py.md#interface-StorageConflictError) | class | ×8 | ×10 | A file changed after the caller read the revision it is trying to save. | `src/lib/storage/data_store.py:24-25` |
| [`ABSENT`](storage/data_store.py.md#interface-ABSENT) | constant | ×7 | ×13 |  | `src/lib/storage/data_store.py:64` |
| [`library_pdf`](storage/storage_namespace.py.md#interface-library_pdf) | function | ×6 | ×11 |  | `src/lib/storage/storage_namespace.py:63-64` |
| [`listen`](storage/postgres_pool.py.md#interface-listen) | function | ×6 | ×7 | The payloads sent to *channel* of the pool's database from now on, over a connection outside the pool. | `src/lib/storage/postgres_pool.py:129-137` |
| [`Asset`](storage/asset_store.py.md#interface-Asset) | class | ×5 | ×11 |  | `src/lib/storage/asset_store.py:34-42` |
| [`NOTE`](storage/storage_namespace.py.md#interface-NOTE) | constant | ×5 | ×10 |  | `src/lib/storage/storage_namespace.py:11` |
| [`PostgresDataStore`](storage/postgres_data_store.py.md#interface-PostgresDataStore) | class | ×5 | ×8 | One user's files. Every write and delete is logged for the user's devices. | `src/lib/storage/postgres_data_store.py:28-336` |
| [`GRAPH`](storage/storage_namespace.py.md#interface-GRAPH) | constant | ×4 | ×5 |  | `src/lib/storage/storage_namespace.py:13` |
| [`Revision`](storage/data_store.py.md#interface-Revision) | class | ×4 | ×18 | Names one state of a stored file. Only its store can read the token. | `src/lib/storage/data_store.py:57-60` |
| [`database_url`](storage/db_schema.py.md#interface-database_url) | function | ×4 | ×4 | *explicit_url*, else that of the environment. RuntimeError without either. | `src/lib/storage/db_schema.py:55-62` |
| [`project_json`](storage/storage_namespace.py.md#interface-project_json) | function | ×4 | ×13 | A project's state: kanban, tabs, files, linked root. | `src/lib/storage/storage_namespace.py:51-53` |
| [`read_text`](storage/data_store.py.md#interface-read_text) | function | ×4 | ×7 |  | `src/lib/storage/data_store.py:139-141` |
| [`retry_on_conflict`](storage/data_store.py.md#interface-retry_on_conflict) | function | ×4 | ×4 | Run *operation*, again after each conflict with another writer. | `src/lib/storage/data_store.py:28-41` |
| [`ATTACHMENT`](storage/storage_namespace.py.md#interface-ATTACHMENT) | constant | ×3 | ×6 |  | `src/lib/storage/storage_namespace.py:12` |
| [`CHAT`](storage/storage_namespace.py.md#interface-CHAT) | constant | ×3 | ×14 |  | `src/lib/storage/storage_namespace.py:9` |
| [`JsonDocs`](storage/json_docs.py.md#interface-JsonDocs) | class | ×3 | ×6 |  | `src/lib/storage/json_docs.py:17-101` |
| [`NameTaken`](storage/data_store.py.md#interface-NameTaken) | class | ×3 | ×6 | Something else already has the name or key an item was to get. | `src/lib/storage/data_store.py:44-45` |
| [`PDFS`](storage/storage_namespace.py.md#interface-PDFS) | constant | ×3 | ×9 |  | `src/lib/storage/storage_namespace.py:19` |
| [`PROMPT`](storage/storage_namespace.py.md#interface-PROMPT) | constant | ×3 | ×13 |  | `src/lib/storage/storage_namespace.py:14` |
| [`architecture_prefix`](storage/storage_namespace.py.md#interface-architecture_prefix) | function | ×3 | ×3 | A project's LikeC4 workspace: `.c4` sources and the saved layouts in `.likec4/`. | `src/lib/storage/storage_namespace.py:83-85` |
| [`pdf_stem`](storage/storage_namespace.py.md#interface-pdf_stem) | function | ×3 | ×7 | *name* without its `.pdf` suffix in any case, by which its MinerU output is stored. | `src/lib/storage/storage_namespace.py:67-69` |
| [`resolve_user`](storage/identity_store.py.md#interface-resolve_user) | function | ×3 | ×3 | The user owning *login*, registered with *device_id* when new. | `src/lib/storage/identity_store.py:18-55` |
| [`upload_id`](storage/storage_namespace.py.md#interface-upload_id) | function | ×3 | ×7 | `&lt;chat id>/&lt;name>` of the chat upload at *key*, the same after its project was renamed. None for any other key. | `src/lib/storage/storage_namespace.py:104-111` |
| [`Entry`](storage/data_store.py.md#interface-Entry) | class | ×2 | ×7 | A stored file or directory. A directory has neither size, revision nor `modified`, the time of a file's last write. | `src/lib/storage/data_store.py:68-75` |
| [`MODEL`](storage/storage_namespace.py.md#interface-MODEL) | constant | ×2 | ×7 |  | `src/lib/storage/storage_namespace.py:17` |
| [`Meta`](storage/data_store.py.md#interface-Meta) | constant | ×2 | ×10 |  | `src/lib/storage/data_store.py:14` |
| [`PROJECT`](storage/storage_namespace.py.md#interface-PROJECT) | constant | ×2 | ×6 |  | `src/lib/storage/storage_namespace.py:10` |
| [`PROJECTS_META`](storage/storage_namespace.py.md#interface-PROJECTS_META) | constant | ×2 | ×7 |  | `src/lib/storage/storage_namespace.py:29` |
| [`PROJECT_JSON`](storage/storage_namespace.py.md#interface-PROJECT_JSON) | constant | ×2 | ×4 |  | `src/lib/storage/storage_namespace.py:26` |
| [`UserSettings`](storage/user_settings.py.md#interface-UserSettings) | class | ×2 | ×8 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/storage/user_settings.py:71-91` |
| [`UserSettingsStore`](storage/user_settings.py.md#interface-UserSettingsStore) | class | ×2 | ×4 |  | `src/lib/storage/user_settings.py:115-132` |
| [`WORKBENCH_CHATS`](storage/storage_namespace.py.md#interface-WORKBENCH_CHATS) | constant | ×2 | ×5 |  | `src/lib/storage/storage_namespace.py:25` |
| [`chat_upload_prefix`](storage/storage_namespace.py.md#interface-chat_upload_prefix) | function | ×2 | ×2 | Where a chat's attachments lie, *slug* being the project it belongs to. | `src/lib/storage/storage_namespace.py:88-93` |
| [`create_text`](storage/data_store.py.md#interface-create_text) | function | ×2 | ×2 | Store a new file at *key*, FileExistsError when the key is taken. | `src/lib/storage/data_store.py:148-150` |
| [`library_markdown`](storage/storage_namespace.py.md#interface-library_markdown) | function | ×2 | ×5 | MinerU markdown extracted from the library PDF with *stem*. | `src/lib/storage/storage_namespace.py:72-74` |
| [`overwrite_text`](storage/data_store.py.md#interface-overwrite_text) | function | ×2 | ×3 |  | `src/lib/storage/data_store.py:169-170` |
| [`project_document_prefix`](storage/storage_namespace.py.md#interface-project_document_prefix) | function | ×2 | ×3 |  | `src/lib/storage/storage_namespace.py:47-48` |
| [`upgrade`](storage/db_schema.py.md#interface-upgrade) | function | ×2 | ×2 | Apply all pending steps of *directory*, by default the app's own, or none; return their names. | `src/lib/storage/db_schema.py:108-130` |
| [`ByteStore`](storage/data_store.py.md#interface-ByteStore) | class | ×1 | ×1 | Files by key, in the database or in a workspace directory. | `src/lib/storage/data_store.py:78-86` |
| [`CHANNEL`](storage/changes.py.md#interface-CHANNEL) | constant | ×1 | ×1 |  | `src/lib/storage/changes.py:17` |
| [`DatabaseCopyError`](storage/database_copy.py.md#interface-DatabaseCopyError) | class | ×1 | ×1 | A database could not be copied. The message is fit for the user and holds no password. | `src/lib/storage/database_copy.py:56-57` |
| [`EVENT_KEYS`](storage/changes.py.md#interface-EVENT_KEYS) | constant | ×1 | ×1 |  | `src/lib/storage/changes.py:18` |
| [`MEMORY`](storage/storage_namespace.py.md#interface-MEMORY) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:16` |
| [`META_JSON`](storage/storage_namespace.py.md#interface-META_JSON) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:28` |
| [`MINERU`](storage/storage_namespace.py.md#interface-MINERU) | constant | ×1 | ×2 |  | `src/lib/storage/storage_namespace.py:20` |
| [`NotEnoughSpaceError`](storage/database_copy.py.md#interface-NotEnoughSpaceError) | class | ×1 | ×1 | The disk has no room for the copy. Nothing was touched, so it can be tried again once there is. | `src/lib/storage/database_copy.py:60-61` |
| [`PDF_ANNOTATION`](storage/storage_namespace.py.md#interface-PDF_ANNOTATION) | constant | ×1 | ×5 |  | `src/lib/storage/storage_namespace.py:22` |
| [`RESERVE_BYTES`](storage/database_copy.py.md#interface-RESERVE_BYTES) | constant | ×1 | ×1 |  | `src/lib/storage/database_copy.py:22` |
| [`SANDBOX`](storage/storage_namespace.py.md#interface-SANDBOX) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:21` |
| [`SchemaMisfit`](storage/db_schema.py.md#interface-SchemaMisfit) | class | ×1 | ×1 | A database cannot go on with the schema steps of a folder. The message says why. | `src/lib/storage/db_schema.py:42-43` |
| [`StorageError`](storage/data_store.py.md#interface-StorageError) | class | ×1 | ×1 | The configured persistent storage could not complete an operation. | `src/lib/storage/data_store.py:20-21` |
| [`WORKBENCH`](storage/storage_namespace.py.md#interface-WORKBENCH) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:23` |
| [`bring_copy_to_steps`](storage/db_schema.py.md#interface-bring_copy_to_steps) | function | ×1 | ×1 | Apply the pending steps of *directory* to a copy made of the database *source_url*, which is only read. | `src/lib/storage/db_schema.py:133-153` |
| [`chat_upload`](storage/storage_namespace.py.md#interface-chat_upload) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:100-101` |
| [`close_postgres_pool`](storage/postgres_pool.py.md#interface-close_postgres_pool) | function | ×1 | ×1 |  | `src/lib/storage/postgres_pool.py:121-125` |
| [`copy_database`](storage/database_copy.py.md#interface-copy_database) | function | ×1 | ×1 | Make database *name* on the server of *source_url* with the source's schema and rows, replacing one of that name. | `src/lib/storage/database_copy.py:64-85` |
| [`free_disk_bytes`](storage/database_copy.py.md#interface-free_disk_bytes) | function | ×1 | ×1 | The free space of the disk that holds the databases. | `src/lib/storage/database_copy.py:120-125` |
| [`head_cursor`](storage/changes.py.md#interface-head_cursor) | function | ×1 | ×1 | The user's highest sequence number, 0 before their first change. | `src/lib/storage/changes.py:91-94` |
| [`latest_changes`](storage/changes.py.md#interface-latest_changes) | function | ×1 | ×1 | The user's latest change per resource after the sequence number *since*, oldest first, keyed by `EVENT_KEYS`. | `src/lib/storage/changes.py:72-88` |
| [`library_images_prefix`](storage/storage_namespace.py.md#interface-library_images_prefix) | function | ×1 | ×2 | MinerU images extracted from the library PDF with *stem*. | `src/lib/storage/storage_namespace.py:77-79` |
| [`pdf_annotations`](storage/storage_namespace.py.md#interface-pdf_annotations) | function | ×1 | ×2 | The canvas with the annotations of the PDF whose bytes have this hash. | `src/lib/storage/storage_namespace.py:119-121` |
| [`project_attachment_prefix`](storage/storage_namespace.py.md#interface-project_attachment_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:96-97` |
| [`project_dir`](storage/storage_namespace.py.md#interface-project_dir) | function | ×1 | ×5 | A project's directory of chats. ValueError when *slug* is empty or holds a path separator. | `src/lib/storage/storage_namespace.py:56-60` |
| [`project_document`](storage/storage_namespace.py.md#interface-project_document) | function | ×1 | ×3 |  | `src/lib/storage/storage_namespace.py:43-44` |
| [`read_text_or_none`](storage/data_store.py.md#interface-read_text_or_none) | function | ×1 | ×2 |  | `src/lib/storage/data_store.py:153-157` |
| [`sandbox_asset`](storage/storage_namespace.py.md#interface-sandbox_asset) | function | ×1 | ×2 | An asset of the sandbox, one for all chats that hold the same content. | `src/lib/storage/storage_namespace.py:114-116` |
| [`write_settings`](storage/user_settings.py.md#interface-write_settings) | function | ×1 | ×1 | Replace the user's stored settings in the caller's transaction, which locked them, and tell the user's devices what… | `src/lib/storage/user_settings.py:108-112` |
| [`write_text`](storage/data_store.py.md#interface-write_text) | function | ×1 | ×3 |  | `src/lib/storage/data_store.py:144-145` |

**`AssetStore`** · `src/lib/storage/asset_store.py:45-173` · class · ×16 files · ×63 uses

```python
class AssetStore
```

One user's binary assets.

**`StorageNotFoundError`** · `src/lib/storage/data_store.py:48-49` · class · ×16 files · ×30 uses

```python
class StorageNotFoundError(StorageError, FileNotFoundError)
```

No file is stored under the key.

**`get_postgres_pool`** · `src/lib/storage/postgres_pool.py:105-118` · function · ×16 files · ×64 uses

```python
def get_postgres_pool() -> ConnectionPool
```

**`DataStore`** · `src/lib/storage/data_store.py:89-136` · class · ×15 files · ×52 uses

```python
class DataStore(ByteStore, Protocol)
```

One user's files by key.

- A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is taken
- Every write replaces the file's meta, or clears it when none is given

**`InvalidStorageKey`** · `src/lib/storage/data_store.py:52-53` · class · ×15 files · ×18 uses

```python
class InvalidStorageKey(ValueError)
```

The key is empty, absolute or leaves the storage root.

**`validate_key`** · `src/lib/storage/data_store.py:173-189` · function · ×15 files · ×20 uses

```python
def validate_key(key: str, *, allow_empty: bool = False) -> str
```

*key* in its normal form, InvalidStorageKey when it is empty, absolute or leaves the storage root.

**`UserScope`** · `src/lib/storage/changes.py:28-69` · class · ×11 files · ×36 uses

```python
class UserScope
```

The user, and the device (one loaded page) they act from, that database access is limited to.

**`StorageConflictError`** · `src/lib/storage/data_store.py:24-25` · class · ×8 files · ×10 uses

```python
class StorageConflictError(StorageError)
```

A file changed after the caller read the revision it is trying to save.

**`ABSENT`** · `src/lib/storage/data_store.py:64` · constant · ×7 files · ×13 uses

```python
ABSENT
```

**`library_pdf`** · `src/lib/storage/storage_namespace.py:63-64` · function · ×6 files · ×11 uses

```python
def library_pdf(name: str) -> str
```

**`listen`** · `src/lib/storage/postgres_pool.py:129-137` · function · ×6 files · ×7 uses

```python
async def listen(pool: ConnectionPool, channel: str) -> AsyncIterator[AsyncIterator[str]]
```

The payloads sent to *channel* of the pool's database from now on, over a connection outside the pool.

**`Asset`** · `src/lib/storage/asset_store.py:34-42` · class · ×5 files · ×11 uses

```python
class Asset
```

**`NOTE`** · `src/lib/storage/storage_namespace.py:11` · constant · ×5 files · ×10 uses

```python
NOTE
```

**`PostgresDataStore`** · `src/lib/storage/postgres_data_store.py:28-336` · class · ×5 files · ×8 uses

```python
class PostgresDataStore
```

One user's files. Every write and delete is logged for the user's devices.

**`GRAPH`** · `src/lib/storage/storage_namespace.py:13` · constant · ×4 files · ×5 uses

```python
GRAPH
```

**`Revision`** · `src/lib/storage/data_store.py:57-60` · class · ×4 files · ×18 uses

```python
class Revision
```

Names one state of a stored file. Only its store can read the token.

**`database_url`** · `src/lib/storage/db_schema.py:55-62` · function · ×4 files · ×4 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

*explicit_url*, else that of the environment. RuntimeError without either.

**`project_json`** · `src/lib/storage/storage_namespace.py:51-53` · function · ×4 files · ×13 uses

```python
def project_json(slug: str) -> str
```

A project's state: kanban, tabs, files, linked root.

**`read_text`** · `src/lib/storage/data_store.py:139-141` · function · ×4 files · ×7 uses

```python
def read_text(store: DataStore, key: str) -> tuple[str, Revision]
```

**`retry_on_conflict`** · `src/lib/storage/data_store.py:28-41` · function · ×4 files · ×4 uses

```python
def retry_on_conflict[Result](
    operation: Callable[[], Result], give_up_message: str, *, on_conflict: Callable[[], None] | None = None,
) -> Result
```

Run *operation*, again after each conflict with another writer.

StorageConflictError with *give_up_message* once that keeps happening. *on_conflict* runs after every conflict.

**`ATTACHMENT`** · `src/lib/storage/storage_namespace.py:12` · constant · ×3 files · ×6 uses

```python
ATTACHMENT
```

**`CHAT`** · `src/lib/storage/storage_namespace.py:9` · constant · ×3 files · ×14 uses

```python
CHAT
```

**`JsonDocs`** · `src/lib/storage/json_docs.py:17-101` · class · ×3 files · ×6 uses

```python
class JsonDocs
```

**`NameTaken`** · `src/lib/storage/data_store.py:44-45` · class · ×3 files · ×6 uses

```python
class NameTaken(StorageError)
```

Something else already has the name or key an item was to get.

**`PDFS`** · `src/lib/storage/storage_namespace.py:19` · constant · ×3 files · ×9 uses

```python
PDFS
```

**`PROMPT`** · `src/lib/storage/storage_namespace.py:14` · constant · ×3 files · ×13 uses

```python
PROMPT
```

**`architecture_prefix`** · `src/lib/storage/storage_namespace.py:83-85` · function · ×3 files · ×3 uses

```python
def architecture_prefix(slug: str) -> str
```

A project's LikeC4 workspace: `.c4` sources and the saved layouts in `.likec4/`.

**`pdf_stem`** · `src/lib/storage/storage_namespace.py:67-69` · function · ×3 files · ×7 uses

```python
def pdf_stem(name: str) -> str
```

*name* without its `.pdf` suffix in any case, by which its MinerU output is stored.

**`resolve_user`** · `src/lib/storage/identity_store.py:18-55` · function · ×3 files · ×3 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

The user owning *login*, registered with *device_id* when new.

Refreshes the device every `DEVICE_SEEN_INTERVAL` and then removes the user's devices unseen for `DEVICE_RETENTION`.

**`upload_id`** · `src/lib/storage/storage_namespace.py:104-111` · function · ×3 files · ×7 uses

```python
def upload_id(key: str) -> str | None
```

`<chat id>/<name>` of the chat upload at *key*, the same after its project was renamed. None for any other key.

**`Entry`** · `src/lib/storage/data_store.py:68-75` · class · ×2 files · ×7 uses

```python
class Entry
```

A stored file or directory. A directory has neither size, revision nor `modified`, the time of a file's last write.

**`MODEL`** · `src/lib/storage/storage_namespace.py:17` · constant · ×2 files · ×7 uses

```python
MODEL
```

**`Meta`** · `src/lib/storage/data_store.py:14` · constant · ×2 files · ×10 uses

```python
Meta
```

**`PROJECT`** · `src/lib/storage/storage_namespace.py:10` · constant · ×2 files · ×6 uses

```python
PROJECT
```

**`PROJECTS_META`** · `src/lib/storage/storage_namespace.py:29` · constant · ×2 files · ×7 uses

```python
PROJECTS_META
```

**`PROJECT_JSON`** · `src/lib/storage/storage_namespace.py:26` · constant · ×2 files · ×4 uses

```python
PROJECT_JSON
```

**`UserSettings`** · `src/lib/storage/user_settings.py:71-91` · class · ×2 files · ×8 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

**`UserSettingsStore`** · `src/lib/storage/user_settings.py:115-132` · class · ×2 files · ×4 uses

```python
class UserSettingsStore
```

**`WORKBENCH_CHATS`** · `src/lib/storage/storage_namespace.py:25` · constant · ×2 files · ×5 uses

```python
WORKBENCH_CHATS
```

**`chat_upload_prefix`** · `src/lib/storage/storage_namespace.py:88-93` · function · ×2 files · ×2 uses

```python
def chat_upload_prefix(chat_id: str, slug: str | None = None) -> str
```

Where a chat's attachments lie, *slug* being the project it belongs to.

**`create_text`** · `src/lib/storage/data_store.py:148-150` · function · ×2 files · ×2 uses

```python
def create_text(store: DataStore, key: str, content: str) -> Revision
```

Store a new file at *key*, FileExistsError when the key is taken.

**`library_markdown`** · `src/lib/storage/storage_namespace.py:72-74` · function · ×2 files · ×5 uses

```python
def library_markdown(stem: str) -> str
```

MinerU markdown extracted from the library PDF with *stem*.

**`overwrite_text`** · `src/lib/storage/data_store.py:169-170` · function · ×2 files · ×3 uses

```python
def overwrite_text(store: DataStore, key: str, content: str) -> Revision
```

**`project_document_prefix`** · `src/lib/storage/storage_namespace.py:47-48` · function · ×2 files · ×3 uses

```python
def project_document_prefix(slug: str) -> str
```

**`upgrade`** · `src/lib/storage/db_schema.py:108-130` · function · ×2 files · ×2 uses

```python
def upgrade(url: str, directory: Path | None = None) -> list[str]
```

Apply all pending steps of *directory*, by default the app's own, or none; return their names.

RuntimeError when an applied one was edited, or the database misses steps the base replaced.

**`ByteStore`** · `src/lib/storage/data_store.py:78-86` · class · ×1 files · ×1 uses

```python
class ByteStore(Protocol)
```

Files by key, in the database or in a workspace directory.

**`CHANNEL`** · `src/lib/storage/changes.py:17` · constant · ×1 files · ×1 uses

```python
CHANNEL
```

**`DatabaseCopyError`** · `src/lib/storage/database_copy.py:56-57` · class · ×1 files · ×1 uses

```python
class DatabaseCopyError(RuntimeError)
```

A database could not be copied. The message is fit for the user and holds no password.

**`EVENT_KEYS`** · `src/lib/storage/changes.py:18` · constant · ×1 files · ×1 uses

```python
EVENT_KEYS
```

**`MEMORY`** · `src/lib/storage/storage_namespace.py:16` · constant · ×1 files · ×1 uses

```python
MEMORY
```

**`META_JSON`** · `src/lib/storage/storage_namespace.py:28` · constant · ×1 files · ×1 uses

```python
META_JSON
```

**`MINERU`** · `src/lib/storage/storage_namespace.py:20` · constant · ×1 files · ×2 uses

```python
MINERU
```

**`NotEnoughSpaceError`** · `src/lib/storage/database_copy.py:60-61` · class · ×1 files · ×1 uses

```python
class NotEnoughSpaceError(DatabaseCopyError)
```

The disk has no room for the copy. Nothing was touched, so it can be tried again once there is.

**`PDF_ANNOTATION`** · `src/lib/storage/storage_namespace.py:22` · constant · ×1 files · ×5 uses

```python
PDF_ANNOTATION
```

**`RESERVE_BYTES`** · `src/lib/storage/database_copy.py:22` · constant · ×1 files · ×1 uses

```python
RESERVE_BYTES
```

**`SANDBOX`** · `src/lib/storage/storage_namespace.py:21` · constant · ×1 files · ×1 uses

```python
SANDBOX
```

**`SchemaMisfit`** · `src/lib/storage/db_schema.py:42-43` · class · ×1 files · ×1 uses

```python
class SchemaMisfit(RuntimeError)
```

A database cannot go on with the schema steps of a folder. The message says why.

**`StorageError`** · `src/lib/storage/data_store.py:20-21` · class · ×1 files · ×1 uses

```python
class StorageError(RuntimeError)
```

The configured persistent storage could not complete an operation.

**`WORKBENCH`** · `src/lib/storage/storage_namespace.py:23` · constant · ×1 files · ×1 uses

```python
WORKBENCH
```

**`bring_copy_to_steps`** · `src/lib/storage/db_schema.py:133-153` · function · ×1 files · ×1 uses

```python
def bring_copy_to_steps(copy_url: str, source_url: str, directory: Path) -> None
```

Apply the pending steps of *directory* to a copy made of the database *source_url*, which is only read.

- `SchemaMisfit`, the copy unchanged, when it applied a step that neither *directory* nor the source has as it was
  then, or when a step does not apply
- `psycopg.OperationalError` when the server fails, which says nothing about the copy
- A folder without steps fits every copy

**`chat_upload`** · `src/lib/storage/storage_namespace.py:100-101` · function · ×1 files · ×1 uses

```python
def chat_upload(chat_id: str, name: str, slug: str | None = None) -> str
```

**`close_postgres_pool`** · `src/lib/storage/postgres_pool.py:121-125` · function · ×1 files · ×1 uses

```python
def close_postgres_pool() -> None
```

**`copy_database`** · `src/lib/storage/database_copy.py:64-85` · function · ×1 files · ×1 uses

```python
def copy_database(source_url: str, name: str, without_rows: Sequence[str] = ()) -> None
```

Make database *name* on the server of *source_url* with the source's schema and rows, replacing one of that name.

- *without_rows* names tables (`table` or `schema.table`) that stay empty, as does every table whose foreign keys
  lead to one of them
- A failed copy leaves no database *name*. One refused before it starts leaves an earlier one as it was
- A process killed meanwhile leaves a partial database, which the tools may go on filling

**`free_disk_bytes`** · `src/lib/storage/database_copy.py:120-125` · function · ×1 files · ×1 uses

```python
def free_disk_bytes() -> int
```

The free space of the disk that holds the databases.

**`head_cursor`** · `src/lib/storage/changes.py:91-94` · function · ×1 files · ×1 uses

```python
def head_cursor(pool: ConnectionPool, user_id: UUID) -> int
```

The user's highest sequence number, 0 before their first change.

**`latest_changes`** · `src/lib/storage/changes.py:72-88` · function · ×1 files · ×1 uses

```python
def latest_changes(pool: ConnectionPool, user_id: UUID, since: int) -> list[dict]
```

The user's latest change per resource after the sequence number *since*, oldest first, keyed by `EVENT_KEYS`.

**`library_images_prefix`** · `src/lib/storage/storage_namespace.py:77-79` · function · ×1 files · ×2 uses

```python
def library_images_prefix(stem: str) -> str
```

MinerU images extracted from the library PDF with *stem*.

**`pdf_annotations`** · `src/lib/storage/storage_namespace.py:119-121` · function · ×1 files · ×2 uses

```python
def pdf_annotations(sha256: str) -> str
```

The canvas with the annotations of the PDF whose bytes have this hash.

**`project_attachment_prefix`** · `src/lib/storage/storage_namespace.py:96-97` · function · ×1 files · ×1 uses

```python
def project_attachment_prefix(slug: str) -> str
```

**`project_dir`** · `src/lib/storage/storage_namespace.py:56-60` · function · ×1 files · ×5 uses

```python
def project_dir(slug: str) -> str
```

A project's directory of chats. ValueError when *slug* is empty or holds a path separator.

**`project_document`** · `src/lib/storage/storage_namespace.py:43-44` · function · ×1 files · ×3 uses

```python
def project_document(slug: str, name: str) -> str
```

**`read_text_or_none`** · `src/lib/storage/data_store.py:153-157` · function · ×1 files · ×2 uses

```python
def read_text_or_none(store: DataStore, key: str) -> str | None
```

**`sandbox_asset`** · `src/lib/storage/storage_namespace.py:114-116` · function · ×1 files · ×2 uses

```python
def sandbox_asset(sha256: str) -> str
```

An asset of the sandbox, one for all chats that hold the same content.

**`write_settings`** · `src/lib/storage/user_settings.py:108-112` · function · ×1 files · ×1 uses

```python
def write_settings(connection: Connection, scope: UserScope, settings: dict[str, Any], changed_names: Iterable[str]) -> None
```

Replace the user's stored settings in the caller's transaction, which locked them, and tell the user's devices what changed.

**`write_text`** · `src/lib/storage/data_store.py:144-145` · function · ×1 files · ×3 uses

```python
def write_text(store: DataStore, key: str, content: str, *, expected: Revision | None = None) -> Revision
```
