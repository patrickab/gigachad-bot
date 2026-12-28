# `src/lib/storage`

Keeps the users' data in PostgreSQL: documents, binary assets, settings, identities, changes and the schema.

The backend and the other packages of the backend's library reach the database through this package, so how content is stored has one home. It builds only on the foundation package.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`__init__.py`](storage/__init__.py.md)                       | ? |
| [`asset_store.py`](storage/asset_store.py.md)                 | Stores the app's binary content (uploads, PDFs, drawings) in PostgreSQL, addressed by a logical path. |
| [`changes.py`](storage/changes.py.md)                         | Records what changed in each user's data, so that the user's other devices can catch up. |
| [`data_store.py`](storage/data_store.py.md)                   | Defines the storage contract for the app's files: what a store must offer, its errors and its key rules. |
| [`database_copy.py`](storage/database_copy.py.md)             | Copies a PostgreSQL database under a new name on the same server, for previews that work on real data. |
| [`db_schema.py`](storage/db_schema.py.md)                     | Apply checksum-protected PostgreSQL schema steps. |
| [`identity_store.py`](storage/identity_store.py.md)           | Maps a trusted login name to its database user and keeps track of the user's browser devices. |
| [`json_docs.py`](storage/json_docs.py.md)                     | Reads and writes JSON documents by storage key, with metadata kept beside them. |
| [`postgres_data_store.py`](storage/postgres_data_store.py.md) | Keeps a user's documents as rows in PostgreSQL, behind the app's storage interface. |
| [`postgres_pool.py`](storage/postgres_pool.py.md)             | The process's PostgreSQL connection pool, which records slow statements, and listening to a NOTIFY channel. |
| [`pyproject.toml`](storage/pyproject.toml.md)                 | ? |
| [`storage_namespace.py`](storage/storage_namespace.py.md)     | The storage keys of everything the app keeps in the database: one constant or function per kind of content. |
| [`user_settings.py`](storage/user_settings.py.md)             | The settings that follow a user to every device. Only what the user changed is stored, the frontend knows the defaults. |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/foundation/`](foundation.md)

## Imported by

- [`factory/`](../../factory.md)
- [`perf/`](../../perf.md)
- [`scripts/`](../../scripts.md)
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
| [`AssetStore`](storage/asset_store.py.md#interface-AssetStore) | class | ×17 | ×64 | One user's binary assets. | `src/lib/storage/asset_store.py:45-177` |
| [`StorageNotFoundError`](storage/data_store.py.md#interface-StorageNotFoundError) | class | ×17 | ×31 | No file is stored under the key. | `src/lib/storage/data_store.py:29-30` |
| [`DataStore`](storage/data_store.py.md#interface-DataStore) | class | ×16 | ×53 | One user's files by key. | `src/lib/storage/data_store.py:70-117` |
| [`InvalidStorageKey`](storage/data_store.py.md#interface-InvalidStorageKey) | class | ×15 | ×18 | The key is empty, absolute or leaves the storage root. | `src/lib/storage/data_store.py:33-34` |
| [`get_postgres_pool`](storage/postgres_pool.py.md#interface-get_postgres_pool) | function | ×15 | ×64 |  | `src/lib/storage/postgres_pool.py:105-118` |
| [`validate_key`](storage/data_store.py.md#interface-validate_key) | function | ×15 | ×20 | *key* in its normal form, InvalidStorageKey when it is empty, absolute or leaves the storage root. | `src/lib/storage/data_store.py:154-170` |
| [`UserScope`](storage/changes.py.md#interface-UserScope) | class | ×12 | ×37 | The user, and the device they act from, that database access is limited to. | `src/lib/storage/changes.py:28-69` |
| [`StorageConflictError`](storage/data_store.py.md#interface-StorageConflictError) | class | ×10 | ×17 | A file changed after the caller read the revision it is trying to save. | `src/lib/storage/data_store.py:21-22` |
| [`ABSENT`](storage/data_store.py.md#interface-ABSENT) | constant | ×7 | ×13 |  | `src/lib/storage/data_store.py:45` |
| [`library_pdf`](storage/storage_namespace.py.md#interface-library_pdf) | function | ×6 | ×11 |  | `src/lib/storage/storage_namespace.py:65-66` |
| [`listen`](storage/postgres_pool.py.md#interface-listen) | function | ×6 | ×7 | The payloads sent to *channel* of the pool's database from now on, over a connection outside the pool. | `src/lib/storage/postgres_pool.py:129-137` |
| [`Asset`](storage/asset_store.py.md#interface-Asset) | class | ×5 | ×11 |  | `src/lib/storage/asset_store.py:34-42` |
| [`NOTE`](storage/storage_namespace.py.md#interface-NOTE) | constant | ×5 | ×10 |  | `src/lib/storage/storage_namespace.py:12` |
| [`PostgresDataStore`](storage/postgres_data_store.py.md#interface-PostgresDataStore) | class | ×5 | ×8 | One user's files. Every write and delete is logged for the user's devices. | `src/lib/storage/postgres_data_store.py:28-336` |
| [`database_url`](storage/db_schema.py.md#interface-database_url) | function | ×5 | ×5 | *explicit_url*, else that of the environment. RuntimeError without either. | `src/lib/storage/db_schema.py:40-47` |
| [`GRAPH`](storage/storage_namespace.py.md#interface-GRAPH) | constant | ×4 | ×5 |  | `src/lib/storage/storage_namespace.py:14` |
| [`JsonDocs`](storage/json_docs.py.md#interface-JsonDocs) | class | ×4 | ×7 |  | `src/lib/storage/json_docs.py:17-101` |
| [`Revision`](storage/data_store.py.md#interface-Revision) | class | ×4 | ×18 | Names one state of a stored file. Only its store can read the token. | `src/lib/storage/data_store.py:38-41` |
| [`project_json`](storage/storage_namespace.py.md#interface-project_json) | function | ×4 | ×13 | A project's state: kanban, tabs, files, linked root. | `src/lib/storage/storage_namespace.py:53-55` |
| [`read_text`](storage/data_store.py.md#interface-read_text) | function | ×4 | ×7 |  | `src/lib/storage/data_store.py:120-122` |
| [`ATTACHMENT`](storage/storage_namespace.py.md#interface-ATTACHMENT) | constant | ×3 | ×6 |  | `src/lib/storage/storage_namespace.py:13` |
| [`CHAT`](storage/storage_namespace.py.md#interface-CHAT) | constant | ×3 | ×14 |  | `src/lib/storage/storage_namespace.py:10` |
| [`Meta`](storage/data_store.py.md#interface-Meta) | constant | ×3 | ×11 |  | `src/lib/storage/data_store.py:14` |
| [`NameTaken`](storage/data_store.py.md#interface-NameTaken) | class | ×3 | ×6 | Something else already has the name or key an item was to get. | `src/lib/storage/data_store.py:25-26` |
| [`PDFS`](storage/storage_namespace.py.md#interface-PDFS) | constant | ×3 | ×9 |  | `src/lib/storage/storage_namespace.py:20` |
| [`PROMPT`](storage/storage_namespace.py.md#interface-PROMPT) | constant | ×3 | ×13 |  | `src/lib/storage/storage_namespace.py:15` |
| [`SANDBOX`](storage/storage_namespace.py.md#interface-SANDBOX) | constant | ×3 | ×6 |  | `src/lib/storage/storage_namespace.py:22` |
| [`pdf_stem`](storage/storage_namespace.py.md#interface-pdf_stem) | function | ×3 | ×7 | *name* without its `.pdf` suffix in any case, by which its MinerU output is stored. | `src/lib/storage/storage_namespace.py:69-71` |
| [`resolve_user`](storage/identity_store.py.md#interface-resolve_user) | function | ×3 | ×3 | The user owning *login*, registered with *device_id* when new. Refreshes the device every `DEVICE_SEEN_INTERVAL`. | `src/lib/storage/identity_store.py:16-47` |
| [`sandbox_asset`](storage/storage_namespace.py.md#interface-sandbox_asset) | function | ×3 | ×4 | An asset of the sandbox, one for all chats that hold the same content. | `src/lib/storage/storage_namespace.py:160-162` |
| [`upload_id`](storage/storage_namespace.py.md#interface-upload_id) | function | ×3 | ×7 | `&lt;chat id>/&lt;name>` of the chat upload at *key*, the same after its project was renamed. None for any other key. | `src/lib/storage/storage_namespace.py:106-113` |
| [`DEFAULT_SANDBOX_SCOPE`](storage/storage_namespace.py.md#interface-DEFAULT_SANDBOX_SCOPE) | constant | ×2 | ×2 |  | `src/lib/storage/storage_namespace.py:31` |
| [`Entry`](storage/data_store.py.md#interface-Entry) | class | ×2 | ×7 | A stored file or directory. A directory has neither size, revision nor `modified`, the time of a file's last write. | `src/lib/storage/data_store.py:49-56` |
| [`MODEL`](storage/storage_namespace.py.md#interface-MODEL) | constant | ×2 | ×7 |  | `src/lib/storage/storage_namespace.py:18` |
| [`PROJECT`](storage/storage_namespace.py.md#interface-PROJECT) | constant | ×2 | ×6 |  | `src/lib/storage/storage_namespace.py:11` |
| [`PROJECTS_META`](storage/storage_namespace.py.md#interface-PROJECTS_META) | constant | ×2 | ×7 |  | `src/lib/storage/storage_namespace.py:30` |
| [`PROJECT_JSON`](storage/storage_namespace.py.md#interface-PROJECT_JSON) | constant | ×2 | ×4 |  | `src/lib/storage/storage_namespace.py:27` |
| [`UserSettings`](storage/user_settings.py.md#interface-UserSettings) | class | ×2 | ×8 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/storage/user_settings.py:67-84` |
| [`UserSettingsStore`](storage/user_settings.py.md#interface-UserSettingsStore) | class | ×2 | ×4 |  | `src/lib/storage/user_settings.py:101-119` |
| [`WORKBENCH_CHATS`](storage/storage_namespace.py.md#interface-WORKBENCH_CHATS) | constant | ×2 | ×5 |  | `src/lib/storage/storage_namespace.py:26` |
| [`architecture_prefix`](storage/storage_namespace.py.md#interface-architecture_prefix) | function | ×2 | ×2 | A project's LikeC4 workspace: `.c4` sources and the saved layouts in `.likec4/`. | `src/lib/storage/storage_namespace.py:85-87` |
| [`chat_upload_prefix`](storage/storage_namespace.py.md#interface-chat_upload_prefix) | function | ×2 | ×2 | Where a chat's attachments lie, *slug* being the project it belongs to. | `src/lib/storage/storage_namespace.py:90-95` |
| [`create_text`](storage/data_store.py.md#interface-create_text) | function | ×2 | ×2 | Store a new file at *key*, FileExistsError when the key is taken. | `src/lib/storage/data_store.py:129-131` |
| [`library_markdown`](storage/storage_namespace.py.md#interface-library_markdown) | function | ×2 | ×5 | MinerU markdown extracted from the library PDF with *stem*. | `src/lib/storage/storage_namespace.py:74-76` |
| [`overwrite_text`](storage/data_store.py.md#interface-overwrite_text) | function | ×2 | ×3 |  | `src/lib/storage/data_store.py:150-151` |
| [`parse_sandbox_key`](storage/storage_namespace.py.md#interface-parse_sandbox_key) | function | ×2 | ×3 | The parts of a sandbox manifest or run key, None for any other key. | `src/lib/storage/storage_namespace.py:150-155` |
| [`project_document_prefix`](storage/storage_namespace.py.md#interface-project_document_prefix) | function | ×2 | ×3 |  | `src/lib/storage/storage_namespace.py:49-50` |
| [`upgrade`](storage/db_schema.py.md#interface-upgrade) | function | ×2 | ×2 | Apply all pending steps or none, return their names. RuntimeError when an applied one was edited. | `src/lib/storage/db_schema.py:84-103` |
| [`ByteStore`](storage/data_store.py.md#interface-ByteStore) | class | ×1 | ×1 | Files by key, in the database or in a workspace directory. | `src/lib/storage/data_store.py:59-67` |
| [`CHANNEL`](storage/changes.py.md#interface-CHANNEL) | constant | ×1 | ×1 |  | `src/lib/storage/changes.py:17` |
| [`DatabaseCopyError`](storage/database_copy.py.md#interface-DatabaseCopyError) | class | ×1 | ×1 | A database could not be copied. The message is fit for the user and holds no password. | `src/lib/storage/database_copy.py:53-54` |
| [`EVENT_KEYS`](storage/changes.py.md#interface-EVENT_KEYS) | constant | ×1 | ×1 |  | `src/lib/storage/changes.py:18` |
| [`MEMORY`](storage/storage_namespace.py.md#interface-MEMORY) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:17` |
| [`META_JSON`](storage/storage_namespace.py.md#interface-META_JSON) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:29` |
| [`MINERU`](storage/storage_namespace.py.md#interface-MINERU) | constant | ×1 | ×2 |  | `src/lib/storage/storage_namespace.py:21` |
| [`PDF_ANNOTATION`](storage/storage_namespace.py.md#interface-PDF_ANNOTATION) | constant | ×1 | ×5 |  | `src/lib/storage/storage_namespace.py:23` |
| [`StorageError`](storage/data_store.py.md#interface-StorageError) | class | ×1 | ×1 | The configured persistent storage could not complete an operation. | `src/lib/storage/data_store.py:17-18` |
| [`WORKBENCH`](storage/storage_namespace.py.md#interface-WORKBENCH) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:24` |
| [`chat_upload`](storage/storage_namespace.py.md#interface-chat_upload) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:102-103` |
| [`close_postgres_pool`](storage/postgres_pool.py.md#interface-close_postgres_pool) | function | ×1 | ×1 |  | `src/lib/storage/postgres_pool.py:121-125` |
| [`copy_database`](storage/database_copy.py.md#interface-copy_database) | function | ×1 | ×1 | Make database *name* on the server of *source_url* with the source's schema and rows, replacing one of that name. | `src/lib/storage/database_copy.py:57-78` |
| [`head_cursor`](storage/changes.py.md#interface-head_cursor) | function | ×1 | ×1 | The user's highest sequence number, 0 before their first change. | `src/lib/storage/changes.py:91-94` |
| [`latest_changes`](storage/changes.py.md#interface-latest_changes) | function | ×1 | ×1 | The user's latest change per resource after the sequence number *since*, oldest first, keyed by `EVENT_KEYS`. | `src/lib/storage/changes.py:72-88` |
| [`library_images_prefix`](storage/storage_namespace.py.md#interface-library_images_prefix) | function | ×1 | ×2 | MinerU images extracted from the library PDF with *stem*. | `src/lib/storage/storage_namespace.py:79-81` |
| [`pdf_annotations`](storage/storage_namespace.py.md#interface-pdf_annotations) | function | ×1 | ×2 | The canvas with the annotations of the PDF whose bytes have this hash. | `src/lib/storage/storage_namespace.py:165-167` |
| [`project_attachment_prefix`](storage/storage_namespace.py.md#interface-project_attachment_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:98-99` |
| [`project_dir`](storage/storage_namespace.py.md#interface-project_dir) | function | ×1 | ×5 | A project's directory of chats. ValueError when *slug* is empty or holds a path separator. | `src/lib/storage/storage_namespace.py:58-62` |
| [`project_document`](storage/storage_namespace.py.md#interface-project_document) | function | ×1 | ×3 |  | `src/lib/storage/storage_namespace.py:45-46` |
| [`read_text_or`](storage/data_store.py.md#interface-read_text_or) | function | ×1 | ×2 |  | `src/lib/storage/data_store.py:134-138` |
| [`sandbox_manifest_prefix`](storage/storage_namespace.py.md#interface-sandbox_manifest_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:136-137` |
| [`sandbox_prefix`](storage/storage_namespace.py.md#interface-sandbox_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:120-121` |
| [`sandbox_run_prefix`](storage/storage_namespace.py.md#interface-sandbox_run_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:128-129` |
| [`sandbox_scope`](storage/storage_namespace.py.md#interface-sandbox_scope) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:116-117` |
| [`write_text`](storage/data_store.py.md#interface-write_text) | function | ×1 | ×3 |  | `src/lib/storage/data_store.py:125-126` |

**`AssetStore`** · `src/lib/storage/asset_store.py:45-177` · class · ×17 files · ×64 uses

```python
class AssetStore
```

One user's binary assets.

**`StorageNotFoundError`** · `src/lib/storage/data_store.py:29-30` · class · ×17 files · ×31 uses

```python
class StorageNotFoundError(StorageError, FileNotFoundError)
```

No file is stored under the key.

**`DataStore`** · `src/lib/storage/data_store.py:70-117` · class · ×16 files · ×53 uses

```python
class DataStore(ByteStore, Protocol)
```

One user's files by key.

- A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is taken
- Every write replaces the file's meta, or clears it when none is given

**`InvalidStorageKey`** · `src/lib/storage/data_store.py:33-34` · class · ×15 files · ×18 uses

```python
class InvalidStorageKey(ValueError)
```

The key is empty, absolute or leaves the storage root.

**`get_postgres_pool`** · `src/lib/storage/postgres_pool.py:105-118` · function · ×15 files · ×64 uses

```python
def get_postgres_pool() -> ConnectionPool
```

**`validate_key`** · `src/lib/storage/data_store.py:154-170` · function · ×15 files · ×20 uses

```python
def validate_key(key: str, *, allow_empty: bool = False) -> str
```

*key* in its normal form, InvalidStorageKey when it is empty, absolute or leaves the storage root.

**`UserScope`** · `src/lib/storage/changes.py:28-69` · class · ×12 files · ×37 uses

```python
class UserScope
```

The user, and the device they act from, that database access is limited to.

**`StorageConflictError`** · `src/lib/storage/data_store.py:21-22` · class · ×10 files · ×17 uses

```python
class StorageConflictError(StorageError)
```

A file changed after the caller read the revision it is trying to save.

**`ABSENT`** · `src/lib/storage/data_store.py:45` · constant · ×7 files · ×13 uses

```python
ABSENT
```

**`library_pdf`** · `src/lib/storage/storage_namespace.py:65-66` · function · ×6 files · ×11 uses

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

**`NOTE`** · `src/lib/storage/storage_namespace.py:12` · constant · ×5 files · ×10 uses

```python
NOTE
```

**`PostgresDataStore`** · `src/lib/storage/postgres_data_store.py:28-336` · class · ×5 files · ×8 uses

```python
class PostgresDataStore
```

One user's files. Every write and delete is logged for the user's devices.

**`database_url`** · `src/lib/storage/db_schema.py:40-47` · function · ×5 files · ×5 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

*explicit_url*, else that of the environment. RuntimeError without either.

**`GRAPH`** · `src/lib/storage/storage_namespace.py:14` · constant · ×4 files · ×5 uses

```python
GRAPH
```

**`JsonDocs`** · `src/lib/storage/json_docs.py:17-101` · class · ×4 files · ×7 uses

```python
class JsonDocs
```

**`Revision`** · `src/lib/storage/data_store.py:38-41` · class · ×4 files · ×18 uses

```python
class Revision
```

Names one state of a stored file. Only its store can read the token.

**`project_json`** · `src/lib/storage/storage_namespace.py:53-55` · function · ×4 files · ×13 uses

```python
def project_json(slug: str) -> str
```

A project's state: kanban, tabs, files, linked root.

**`read_text`** · `src/lib/storage/data_store.py:120-122` · function · ×4 files · ×7 uses

```python
def read_text(store: DataStore, key: str) -> tuple[str, Revision]
```

**`ATTACHMENT`** · `src/lib/storage/storage_namespace.py:13` · constant · ×3 files · ×6 uses

```python
ATTACHMENT
```

**`CHAT`** · `src/lib/storage/storage_namespace.py:10` · constant · ×3 files · ×14 uses

```python
CHAT
```

**`Meta`** · `src/lib/storage/data_store.py:14` · constant · ×3 files · ×11 uses

```python
Meta
```

**`NameTaken`** · `src/lib/storage/data_store.py:25-26` · class · ×3 files · ×6 uses

```python
class NameTaken(StorageError)
```

Something else already has the name or key an item was to get.

**`PDFS`** · `src/lib/storage/storage_namespace.py:20` · constant · ×3 files · ×9 uses

```python
PDFS
```

**`PROMPT`** · `src/lib/storage/storage_namespace.py:15` · constant · ×3 files · ×13 uses

```python
PROMPT
```

**`SANDBOX`** · `src/lib/storage/storage_namespace.py:22` · constant · ×3 files · ×6 uses

```python
SANDBOX
```

**`pdf_stem`** · `src/lib/storage/storage_namespace.py:69-71` · function · ×3 files · ×7 uses

```python
def pdf_stem(name: str) -> str
```

*name* without its `.pdf` suffix in any case, by which its MinerU output is stored.

**`resolve_user`** · `src/lib/storage/identity_store.py:16-47` · function · ×3 files · ×3 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

The user owning *login*, registered with *device_id* when new. Refreshes the device every `DEVICE_SEEN_INTERVAL`.

**`sandbox_asset`** · `src/lib/storage/storage_namespace.py:160-162` · function · ×3 files · ×4 uses

```python
def sandbox_asset(sha256: str) -> str
```

An asset of the sandbox, one for all chats that hold the same content.

**`upload_id`** · `src/lib/storage/storage_namespace.py:106-113` · function · ×3 files · ×7 uses

```python
def upload_id(key: str) -> str | None
```

`<chat id>/<name>` of the chat upload at *key*, the same after its project was renamed. None for any other key.

**`DEFAULT_SANDBOX_SCOPE`** · `src/lib/storage/storage_namespace.py:31` · constant · ×2 files · ×2 uses

```python
DEFAULT_SANDBOX_SCOPE
```

**`Entry`** · `src/lib/storage/data_store.py:49-56` · class · ×2 files · ×7 uses

```python
class Entry
```

A stored file or directory. A directory has neither size, revision nor `modified`, the time of a file's last write.

**`MODEL`** · `src/lib/storage/storage_namespace.py:18` · constant · ×2 files · ×7 uses

```python
MODEL
```

**`PROJECT`** · `src/lib/storage/storage_namespace.py:11` · constant · ×2 files · ×6 uses

```python
PROJECT
```

**`PROJECTS_META`** · `src/lib/storage/storage_namespace.py:30` · constant · ×2 files · ×7 uses

```python
PROJECTS_META
```

**`PROJECT_JSON`** · `src/lib/storage/storage_namespace.py:27` · constant · ×2 files · ×4 uses

```python
PROJECT_JSON
```

**`UserSettings`** · `src/lib/storage/user_settings.py:67-84` · class · ×2 files · ×8 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

**`UserSettingsStore`** · `src/lib/storage/user_settings.py:101-119` · class · ×2 files · ×4 uses

```python
class UserSettingsStore
```

**`WORKBENCH_CHATS`** · `src/lib/storage/storage_namespace.py:26` · constant · ×2 files · ×5 uses

```python
WORKBENCH_CHATS
```

**`architecture_prefix`** · `src/lib/storage/storage_namespace.py:85-87` · function · ×2 files · ×2 uses

```python
def architecture_prefix(slug: str) -> str
```

A project's LikeC4 workspace: `.c4` sources and the saved layouts in `.likec4/`.

**`chat_upload_prefix`** · `src/lib/storage/storage_namespace.py:90-95` · function · ×2 files · ×2 uses

```python
def chat_upload_prefix(chat_id: str, slug: str | None = None) -> str
```

Where a chat's attachments lie, *slug* being the project it belongs to.

**`create_text`** · `src/lib/storage/data_store.py:129-131` · function · ×2 files · ×2 uses

```python
def create_text(store: DataStore, key: str, content: str) -> Revision
```

Store a new file at *key*, FileExistsError when the key is taken.

**`library_markdown`** · `src/lib/storage/storage_namespace.py:74-76` · function · ×2 files · ×5 uses

```python
def library_markdown(stem: str) -> str
```

MinerU markdown extracted from the library PDF with *stem*.

**`overwrite_text`** · `src/lib/storage/data_store.py:150-151` · function · ×2 files · ×3 uses

```python
def overwrite_text(store: DataStore, key: str, content: str) -> Revision
```

**`parse_sandbox_key`** · `src/lib/storage/storage_namespace.py:150-155` · function · ×2 files · ×3 uses

```python
def parse_sandbox_key(key: str) -> SandboxKey | None
```

The parts of a sandbox manifest or run key, None for any other key.

**`project_document_prefix`** · `src/lib/storage/storage_namespace.py:49-50` · function · ×2 files · ×3 uses

```python
def project_document_prefix(slug: str) -> str
```

**`upgrade`** · `src/lib/storage/db_schema.py:84-103` · function · ×2 files · ×2 uses

```python
def upgrade(url: str) -> list[str]
```

Apply all pending steps or none, return their names. RuntimeError when an applied one was edited.

**`ByteStore`** · `src/lib/storage/data_store.py:59-67` · class · ×1 files · ×1 uses

```python
class ByteStore(Protocol)
```

Files by key, in the database or in a workspace directory.

**`CHANNEL`** · `src/lib/storage/changes.py:17` · constant · ×1 files · ×1 uses

```python
CHANNEL
```

**`DatabaseCopyError`** · `src/lib/storage/database_copy.py:53-54` · class · ×1 files · ×1 uses

```python
class DatabaseCopyError(RuntimeError)
```

A database could not be copied. The message is fit for the user and holds no password.

**`EVENT_KEYS`** · `src/lib/storage/changes.py:18` · constant · ×1 files · ×1 uses

```python
EVENT_KEYS
```

**`MEMORY`** · `src/lib/storage/storage_namespace.py:17` · constant · ×1 files · ×1 uses

```python
MEMORY
```

**`META_JSON`** · `src/lib/storage/storage_namespace.py:29` · constant · ×1 files · ×1 uses

```python
META_JSON
```

**`MINERU`** · `src/lib/storage/storage_namespace.py:21` · constant · ×1 files · ×2 uses

```python
MINERU
```

**`PDF_ANNOTATION`** · `src/lib/storage/storage_namespace.py:23` · constant · ×1 files · ×5 uses

```python
PDF_ANNOTATION
```

**`StorageError`** · `src/lib/storage/data_store.py:17-18` · class · ×1 files · ×1 uses

```python
class StorageError(RuntimeError)
```

The configured persistent storage could not complete an operation.

**`WORKBENCH`** · `src/lib/storage/storage_namespace.py:24` · constant · ×1 files · ×1 uses

```python
WORKBENCH
```

**`chat_upload`** · `src/lib/storage/storage_namespace.py:102-103` · function · ×1 files · ×1 uses

```python
def chat_upload(chat_id: str, name: str, slug: str | None = None) -> str
```

**`close_postgres_pool`** · `src/lib/storage/postgres_pool.py:121-125` · function · ×1 files · ×1 uses

```python
def close_postgres_pool() -> None
```

**`copy_database`** · `src/lib/storage/database_copy.py:57-78` · function · ×1 files · ×1 uses

```python
def copy_database(source_url: str, name: str, without_rows: Sequence[str] = ()) -> None
```

Make database *name* on the server of *source_url* with the source's schema and rows, replacing one of that name.

- *without_rows* names tables (`table` or `schema.table`) that stay empty, as does every table whose foreign keys
  lead to one of them
- A failed copy leaves no database *name*. One refused before it starts leaves an earlier one as it was
- A process killed meanwhile leaves a partial database, which the tools may go on filling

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

**`library_images_prefix`** · `src/lib/storage/storage_namespace.py:79-81` · function · ×1 files · ×2 uses

```python
def library_images_prefix(stem: str) -> str
```

MinerU images extracted from the library PDF with *stem*.

**`pdf_annotations`** · `src/lib/storage/storage_namespace.py:165-167` · function · ×1 files · ×2 uses

```python
def pdf_annotations(sha256: str) -> str
```

The canvas with the annotations of the PDF whose bytes have this hash.

**`project_attachment_prefix`** · `src/lib/storage/storage_namespace.py:98-99` · function · ×1 files · ×1 uses

```python
def project_attachment_prefix(slug: str) -> str
```

**`project_dir`** · `src/lib/storage/storage_namespace.py:58-62` · function · ×1 files · ×5 uses

```python
def project_dir(slug: str) -> str
```

A project's directory of chats. ValueError when *slug* is empty or holds a path separator.

**`project_document`** · `src/lib/storage/storage_namespace.py:45-46` · function · ×1 files · ×3 uses

```python
def project_document(slug: str, name: str) -> str
```

**`read_text_or`** · `src/lib/storage/data_store.py:134-138` · function · ×1 files · ×2 uses

```python
def read_text_or(store: DataStore, key: str, default: str | None = None) -> str | None
```

**`sandbox_manifest_prefix`** · `src/lib/storage/storage_namespace.py:136-137` · function · ×1 files · ×1 uses

```python
def sandbox_manifest_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

**`sandbox_prefix`** · `src/lib/storage/storage_namespace.py:120-121` · function · ×1 files · ×1 uses

```python
def sandbox_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

**`sandbox_run_prefix`** · `src/lib/storage/storage_namespace.py:128-129` · function · ×1 files · ×1 uses

```python
def sandbox_run_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

**`sandbox_scope`** · `src/lib/storage/storage_namespace.py:116-117` · function · ×1 files · ×1 uses

```python
def sandbox_scope(scope: str) -> str
```

**`write_text`** · `src/lib/storage/data_store.py:125-126` · function · ×1 files · ×3 uses

```python
def write_text(store: DataStore, key: str, content: str, *, expected: Revision | None = None) -> Revision
```
