# `src/lib/storage`

Keeps the users' data in PostgreSQL: documents, binary assets, settings, identities, changes and the schema.

The backend and the other packages of the backend's library reach the database through this package, so how content is stored has one home. It builds only on the foundation package.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`__init__.py`](storage/__init__.py.md)                       | ? |
| [`asset_store.py`](storage/asset_store.py.md)                 | PostgreSQL storage for binary application state (uploads, PDFs, drawings). |
| [`changes.py`](storage/changes.py.md)                         | Records what changed in each user's data, so that the user's other devices can catch up. |
| [`data_store.py`](storage/data_store.py.md)                   | Defines the storage contract for the app's files: what a store must offer, its errors and its key rules. |
| [`database_copy.py`](storage/database_copy.py.md)             | Copies a PostgreSQL database under a new name on the same server, for previews that work on real data. |
| [`db_schema.py`](storage/db_schema.py.md)                     | Apply checksum-protected PostgreSQL schema steps. |
| [`identity_store.py`](storage/identity_store.py.md)           | Maps a trusted login name to its database user and keeps track of the user's browser devices. |
| [`json_docs.py`](storage/json_docs.py.md)                     | JSON documents over a ``DataStore``: one reader with a fallback, one writer in the stored byte format. |
| [`postgres_data_store.py`](storage/postgres_data_store.py.md) | PostgreSQL implementation of the application DataStore contract. |
| [`postgres_pool.py`](storage/postgres_pool.py.md)             | The process-wide PostgreSQL connection pool, and listening to a NOTIFY channel on a connection outside it. |
| [`pyproject.toml`](storage/pyproject.toml.md)                 | ? |
| [`storage_namespace.py`](storage/storage_namespace.py.md)     | Canonical database namespaces for application-owned artifacts. |
| [`user_settings.py`](storage/user_settings.py.md)             | Per-user settings: what follows a user to every device, kept in the `users.settings` jsonb column. |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/foundation/`](foundation.md)

## Imported by

- [`factory/`](../../factory.md)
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
| [`AssetStore`](storage/asset_store.py.md#interface-AssetStore) | class | ×17 | ×62 | A binary asset store permanently scoped to one authenticated user. | `src/lib/storage/asset_store.py:51-186` |
| [`StorageNotFoundError`](storage/data_store.py.md#interface-StorageNotFoundError) | class | ×16 | ×34 | A requested storage key does not exist. | `src/lib/storage/data_store.py:29-30` |
| [`DataStore`](storage/data_store.py.md#interface-DataStore) | class | ×15 | ×50 | Key-addressed byte store. A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is… | `src/lib/storage/data_store.py:68-112` |
| [`get_postgres_pool`](storage/postgres_pool.py.md#interface-get_postgres_pool) | function | ×15 | ×51 | Return the process-wide connection pool for Postgres storage. | `src/lib/storage/postgres_pool.py:21-33` |
| [`InvalidStorageKey`](storage/data_store.py.md#interface-InvalidStorageKey) | class | ×14 | ×17 | A caller supplied an absolute or traversal-containing storage key. | `src/lib/storage/data_store.py:33-34` |
| [`StorageConflictError`](storage/data_store.py.md#interface-StorageConflictError) | class | ×14 | ×28 | A file changed after the caller read the revision it is trying to save. | `src/lib/storage/data_store.py:25-26` |
| [`validate_key`](storage/data_store.py.md#interface-validate_key) | function | ×14 | ×19 | Normalize a logical key and reject paths outside the storage root. | `src/lib/storage/data_store.py:147-164` |
| [`UserScope`](storage/changes.py.md#interface-UserScope) | class | ×12 | ×37 | One authenticated user (and the device acting for them) over the shared connection pool. | `src/lib/storage/changes.py:29-63` |
| [`library_pdf`](storage/storage_namespace.py.md#interface-library_pdf) | function | ×6 | ×10 | A PDF in the user's shared library. | `src/lib/storage/storage_namespace.py:69-71` |
| [`ABSENT`](storage/data_store.py.md#interface-ABSENT) | constant | ×5 | ×9 |  | `src/lib/storage/data_store.py:45` |
| [`Asset`](storage/asset_store.py.md#interface-Asset) | class | ×5 | ×11 |  | `src/lib/storage/asset_store.py:40-48` |
| [`NOTE`](storage/storage_namespace.py.md#interface-NOTE) | constant | ×5 | ×10 |  | `src/lib/storage/storage_namespace.py:17` |
| [`PostgresDataStore`](storage/postgres_data_store.py.md#interface-PostgresDataStore) | class | ×5 | ×8 | A document store permanently scoped to one authenticated user. | `src/lib/storage/postgres_data_store.py:28-349` |
| [`GRAPH`](storage/storage_namespace.py.md#interface-GRAPH) | constant | ×4 | ×5 |  | `src/lib/storage/storage_namespace.py:19` |
| [`JsonDocs`](storage/json_docs.py.md#interface-JsonDocs) | class | ×4 | ×7 | Read and write JSON values by storage key. | `src/lib/storage/json_docs.py:17-102` |
| [`Revision`](storage/data_store.py.md#interface-Revision) | class | ×4 | ×18 | Opaque content revision; a digest of the stored bytes. | `src/lib/storage/data_store.py:38-41` |
| [`database_url`](storage/db_schema.py.md#interface-database_url) | function | ×4 | ×5 | Return an explicit URL or the required runtime configuration value. | `src/lib/storage/db_schema.py:40-47` |
| [`project_json`](storage/storage_namespace.py.md#interface-project_json) | function | ×4 | ×13 | Per-project state (kanban, tabs, files, linked root) in the chat namespace. | `src/lib/storage/storage_namespace.py:57-59` |
| [`read_text`](storage/data_store.py.md#interface-read_text) | function | ×4 | ×7 |  | `src/lib/storage/data_store.py:115-117` |
| [`ATTACHMENT`](storage/storage_namespace.py.md#interface-ATTACHMENT) | constant | ×3 | ×6 |  | `src/lib/storage/storage_namespace.py:18` |
| [`CHAT`](storage/storage_namespace.py.md#interface-CHAT) | constant | ×3 | ×15 |  | `src/lib/storage/storage_namespace.py:15` |
| [`Meta`](storage/data_store.py.md#interface-Meta) | constant | ×3 | ×10 |  | `src/lib/storage/data_store.py:18` |
| [`PDFS`](storage/storage_namespace.py.md#interface-PDFS) | constant | ×3 | ×9 |  | `src/lib/storage/storage_namespace.py:24` |
| [`PROMPT`](storage/storage_namespace.py.md#interface-PROMPT) | constant | ×3 | ×13 |  | `src/lib/storage/storage_namespace.py:20` |
| [`SANDBOX`](storage/storage_namespace.py.md#interface-SANDBOX) | constant | ×3 | ×6 |  | `src/lib/storage/storage_namespace.py:26` |
| [`pdf_stem`](storage/storage_namespace.py.md#interface-pdf_stem) | function | ×3 | ×6 | *name* without a case-insensitive `.pdf` suffix, the stem its MinerU output is keyed by. | `src/lib/storage/storage_namespace.py:74-76` |
| [`resolve_user`](storage/identity_store.py.md#interface-resolve_user) | function | ×3 | ×3 | Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently. | `src/lib/storage/identity_store.py:17-49` |
| [`sandbox_asset`](storage/storage_namespace.py.md#interface-sandbox_asset) | function | ×3 | ×8 | Content-addressed asset key shared across all chats. | `src/lib/storage/storage_namespace.py:172-174` |
| [`upload_id`](storage/storage_namespace.py.md#interface-upload_id) | function | ×3 | ×7 | `&lt;chat id>/&lt;name>` of the chat upload at *key*, None for any other key. | `src/lib/storage/storage_namespace.py:111-121` |
| [`DEFAULT_SANDBOX_SCOPE`](storage/storage_namespace.py.md#interface-DEFAULT_SANDBOX_SCOPE) | constant | ×2 | ×3 |  | `src/lib/storage/storage_namespace.py:35` |
| [`Entry`](storage/data_store.py.md#interface-Entry) | class | ×2 | ×7 | Listing item. `size` and `revision` are None for directories, `modified` (last write) is set for files where it is… | `src/lib/storage/data_store.py:49-55` |
| [`MINERU`](storage/storage_namespace.py.md#interface-MINERU) | constant | ×2 | ×3 |  | `src/lib/storage/storage_namespace.py:25` |
| [`MODEL`](storage/storage_namespace.py.md#interface-MODEL) | constant | ×2 | ×7 |  | `src/lib/storage/storage_namespace.py:23` |
| [`PROJECT`](storage/storage_namespace.py.md#interface-PROJECT) | constant | ×2 | ×6 |  | `src/lib/storage/storage_namespace.py:16` |
| [`PROJECTS_META`](storage/storage_namespace.py.md#interface-PROJECTS_META) | constant | ×2 | ×7 |  | `src/lib/storage/storage_namespace.py:34` |
| [`PROJECT_JSON`](storage/storage_namespace.py.md#interface-PROJECT_JSON) | constant | ×2 | ×4 |  | `src/lib/storage/storage_namespace.py:31` |
| [`UserSettings`](storage/user_settings.py.md#interface-UserSettings) | class | ×2 | ×8 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/storage/user_settings.py:39-57` |
| [`UserSettingsStore`](storage/user_settings.py.md#interface-UserSettingsStore) | class | ×2 | ×5 | One user's settings. | `src/lib/storage/user_settings.py:73-93` |
| [`WORKBENCH_CHATS`](storage/storage_namespace.py.md#interface-WORKBENCH_CHATS) | constant | ×2 | ×4 |  | `src/lib/storage/storage_namespace.py:30` |
| [`architecture_prefix`](storage/storage_namespace.py.md#interface-architecture_prefix) | function | ×2 | ×2 | One LikeC4 workspace per project: its `.c4` sources plus `.likec4/` saved layouts. | `src/lib/storage/storage_namespace.py:90-92` |
| [`chat_upload_prefix`](storage/storage_namespace.py.md#interface-chat_upload_prefix) | function | ×2 | ×2 | Attachment prefix for a chat, project-scoped when *slug* is given. | `src/lib/storage/storage_namespace.py:95-100` |
| [`create_text`](storage/data_store.py.md#interface-create_text) | function | ×2 | ×2 | Store new text at *key*, raising FileExistsError when the key is taken. | `src/lib/storage/data_store.py:124-126` |
| [`library_markdown`](storage/storage_namespace.py.md#interface-library_markdown) | function | ×2 | ×4 | MinerU markdown extracted from the library PDF with *stem*. | `src/lib/storage/storage_namespace.py:79-81` |
| [`listen`](storage/postgres_pool.py.md#interface-listen) | function | ×2 | ×3 | Listen to *channel* of the pool's database on one dedicated connection; yields the payloads committed from now on. | `src/lib/storage/postgres_pool.py:45-52` |
| [`overwrite_text`](storage/data_store.py.md#interface-overwrite_text) | function | ×2 | ×3 |  | `src/lib/storage/data_store.py:143-144` |
| [`parse_sandbox_key`](storage/storage_namespace.py.md#interface-parse_sandbox_key) | function | ×2 | ×3 | The parts of a sandbox manifest or run key, None for any other key. | `src/lib/storage/storage_namespace.py:162-167` |
| [`project_document_prefix`](storage/storage_namespace.py.md#interface-project_document_prefix) | function | ×2 | ×3 |  | `src/lib/storage/storage_namespace.py:53-54` |
| [`sandbox_scope`](storage/storage_namespace.py.md#interface-sandbox_scope) | function | ×2 | ×2 |  | `src/lib/storage/storage_namespace.py:124-125` |
| [`upgrade`](storage/db_schema.py.md#interface-upgrade) | function | ×2 | ×2 | Apply each unapplied step in a single transaction. | `src/lib/storage/db_schema.py:85-104` |
| [`ByteStore`](storage/data_store.py.md#interface-ByteStore) | class | ×1 | ×1 | The key-addressed byte operations shared by the database store and a workspace directory. | `src/lib/storage/data_store.py:58-65` |
| [`DatabaseCopyError`](storage/database_copy.py.md#interface-DatabaseCopyError) | class | ×1 | ×1 | A database could not be copied. The message is fit for the user. | `src/lib/storage/database_copy.py:60-61` |
| [`EVENT_KEYS`](storage/changes.py.md#interface-EVENT_KEYS) | constant | ×1 | ×1 |  | `src/lib/storage/changes.py:19` |
| [`MEMORY`](storage/storage_namespace.py.md#interface-MEMORY) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:22` |
| [`META_JSON`](storage/storage_namespace.py.md#interface-META_JSON) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:33` |
| [`PDF_ANNOTATION`](storage/storage_namespace.py.md#interface-PDF_ANNOTATION) | constant | ×1 | ×5 |  | `src/lib/storage/storage_namespace.py:27` |
| [`StorageError`](storage/data_store.py.md#interface-StorageError) | class | ×1 | ×1 | The configured persistent storage could not complete an operation. | `src/lib/storage/data_store.py:21-22` |
| [`WORKBENCH`](storage/storage_namespace.py.md#interface-WORKBENCH) | constant | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:28` |
| [`chat_upload`](storage/storage_namespace.py.md#interface-chat_upload) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:107-108` |
| [`close_postgres_pool`](storage/postgres_pool.py.md#interface-close_postgres_pool) | function | ×1 | ×1 | Release database connections during backend shutdown. | `src/lib/storage/postgres_pool.py:36-41` |
| [`copy_database`](storage/database_copy.py.md#interface-copy_database) | function | ×1 | ×1 | Make database *name* on the server of *source_url* with the source's schema and rows, replacing one of that name. | `src/lib/storage/database_copy.py:64-85` |
| [`head_cursor`](storage/changes.py.md#interface-head_cursor) | function | ×1 | ×1 | Return this user's highest change sequence, 0 before their first change. | `src/lib/storage/changes.py:89-92` |
| [`latest_changes`](storage/changes.py.md#interface-latest_changes) | function | ×1 | ×1 | Return this user's latest change per resource after `since`, oldest first, keyed by `EVENT_KEYS`. | `src/lib/storage/changes.py:66-86` |
| [`library_images_prefix`](storage/storage_namespace.py.md#interface-library_images_prefix) | function | ×1 | ×2 | MinerU images extracted from the library PDF with *stem*. | `src/lib/storage/storage_namespace.py:84-86` |
| [`pdf_annotations`](storage/storage_namespace.py.md#interface-pdf_annotations) | function | ×1 | ×2 | Annotation canvas of a PDF, keyed by the SHA-256 of its bytes. | `src/lib/storage/storage_namespace.py:177-179` |
| [`project_attachment_prefix`](storage/storage_namespace.py.md#interface-project_attachment_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:103-104` |
| [`project_dir`](storage/storage_namespace.py.md#interface-project_dir) | function | ×1 | ×5 | A project's directory of chats in the chat namespace. Rejects empty slugs and anything with a path separator. | `src/lib/storage/storage_namespace.py:62-66` |
| [`project_document`](storage/storage_namespace.py.md#interface-project_document) | function | ×1 | ×3 |  | `src/lib/storage/storage_namespace.py:49-50` |
| [`read_text_or`](storage/data_store.py.md#interface-read_text_or) | function | ×1 | ×2 | Text stored at *key*, or *default* when the key does not exist. | `src/lib/storage/data_store.py:129-134` |
| [`sandbox_active`](storage/storage_namespace.py.md#interface-sandbox_active) | function | ×1 | ×2 |  | `src/lib/storage/storage_namespace.py:132-133` |
| [`sandbox_manifest`](storage/storage_namespace.py.md#interface-sandbox_manifest) | function | ×1 | ×3 |  | `src/lib/storage/storage_namespace.py:144-145` |
| [`sandbox_manifest_prefix`](storage/storage_namespace.py.md#interface-sandbox_manifest_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:148-149` |
| [`sandbox_prefix`](storage/storage_namespace.py.md#interface-sandbox_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:128-129` |
| [`sandbox_run`](storage/storage_namespace.py.md#interface-sandbox_run) | function | ×1 | ×2 |  | `src/lib/storage/storage_namespace.py:136-137` |
| [`sandbox_run_prefix`](storage/storage_namespace.py.md#interface-sandbox_run_prefix) | function | ×1 | ×1 |  | `src/lib/storage/storage_namespace.py:140-141` |
| [`write_text`](storage/data_store.py.md#interface-write_text) | function | ×1 | ×3 |  | `src/lib/storage/data_store.py:120-121` |

**`AssetStore`** · `src/lib/storage/asset_store.py:51-186` · class · ×17 files · ×62 uses

```python
class AssetStore
```

A binary asset store permanently scoped to one authenticated user.

**`StorageNotFoundError`** · `src/lib/storage/data_store.py:29-30` · class · ×16 files · ×34 uses

```python
class StorageNotFoundError(StorageError, FileNotFoundError)
```

A requested storage key does not exist.

**`DataStore`** · `src/lib/storage/data_store.py:68-112` · class · ×15 files · ×50 uses

```python
class DataStore(ByteStore, Protocol)
```

Key-addressed byte store. A stale `expected` revision raises StorageConflictError, as does `ABSENT` for a key that is taken.

**`get_postgres_pool`** · `src/lib/storage/postgres_pool.py:21-33` · function · ×15 files · ×51 uses

```python
def get_postgres_pool() -> ConnectionPool
```

Return the process-wide connection pool for Postgres storage.

**`InvalidStorageKey`** · `src/lib/storage/data_store.py:33-34` · class · ×14 files · ×17 uses

```python
class InvalidStorageKey(ValueError)
```

A caller supplied an absolute or traversal-containing storage key.

**`StorageConflictError`** · `src/lib/storage/data_store.py:25-26` · class · ×14 files · ×28 uses

```python
class StorageConflictError(StorageError)
```

A file changed after the caller read the revision it is trying to save.

**`validate_key`** · `src/lib/storage/data_store.py:147-164` · function · ×14 files · ×19 uses

```python
def validate_key(key: str, *, allow_empty: bool = False) -> str
```

Normalize a logical key and reject paths outside the storage root.

**`UserScope`** · `src/lib/storage/changes.py:29-63` · class · ×12 files · ×37 uses

```python
class UserScope
```

One authenticated user (and the device acting for them) over the shared connection pool.

**`library_pdf`** · `src/lib/storage/storage_namespace.py:69-71` · function · ×6 files · ×10 uses

```python
def library_pdf(name: str) -> str
```

A PDF in the user's shared library.

**`ABSENT`** · `src/lib/storage/data_store.py:45` · constant · ×5 files · ×9 uses

```python
ABSENT
```

**`Asset`** · `src/lib/storage/asset_store.py:40-48` · class · ×5 files · ×11 uses

```python
class Asset
```

**`NOTE`** · `src/lib/storage/storage_namespace.py:17` · constant · ×5 files · ×10 uses

```python
NOTE
```

**`PostgresDataStore`** · `src/lib/storage/postgres_data_store.py:28-349` · class · ×5 files · ×8 uses

```python
class PostgresDataStore
```

A document store permanently scoped to one authenticated user.

**`GRAPH`** · `src/lib/storage/storage_namespace.py:19` · constant · ×4 files · ×5 uses

```python
GRAPH
```

**`JsonDocs`** · `src/lib/storage/json_docs.py:17-102` · class · ×4 files · ×7 uses

```python
class JsonDocs
```

Read and write JSON values by storage key.

**`Revision`** · `src/lib/storage/data_store.py:38-41` · class · ×4 files · ×18 uses

```python
class Revision
```

Opaque content revision; a digest of the stored bytes.

**`database_url`** · `src/lib/storage/db_schema.py:40-47` · function · ×4 files · ×5 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

Return an explicit URL or the required runtime configuration value.

**`project_json`** · `src/lib/storage/storage_namespace.py:57-59` · function · ×4 files · ×13 uses

```python
def project_json(slug: str) -> str
```

Per-project state (kanban, tabs, files, linked root) in the chat namespace.

**`read_text`** · `src/lib/storage/data_store.py:115-117` · function · ×4 files · ×7 uses

```python
def read_text(store: DataStore, key: str) -> tuple[str, Revision]
```

**`ATTACHMENT`** · `src/lib/storage/storage_namespace.py:18` · constant · ×3 files · ×6 uses

```python
ATTACHMENT
```

**`CHAT`** · `src/lib/storage/storage_namespace.py:15` · constant · ×3 files · ×15 uses

```python
CHAT
```

**`Meta`** · `src/lib/storage/data_store.py:18` · constant · ×3 files · ×10 uses

```python
Meta
```

**`PDFS`** · `src/lib/storage/storage_namespace.py:24` · constant · ×3 files · ×9 uses

```python
PDFS
```

**`PROMPT`** · `src/lib/storage/storage_namespace.py:20` · constant · ×3 files · ×13 uses

```python
PROMPT
```

**`SANDBOX`** · `src/lib/storage/storage_namespace.py:26` · constant · ×3 files · ×6 uses

```python
SANDBOX
```

**`pdf_stem`** · `src/lib/storage/storage_namespace.py:74-76` · function · ×3 files · ×6 uses

```python
def pdf_stem(name: str) -> str
```

*name* without a case-insensitive `.pdf` suffix, the stem its MinerU output is keyed by.

**`resolve_user`** · `src/lib/storage/identity_store.py:17-49` · function · ×3 files · ×3 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently.

**`sandbox_asset`** · `src/lib/storage/storage_namespace.py:172-174` · function · ×3 files · ×8 uses

```python
def sandbox_asset(sha256: str) -> str
```

Content-addressed asset key shared across all chats.

**`upload_id`** · `src/lib/storage/storage_namespace.py:111-121` · function · ×3 files · ×7 uses

```python
def upload_id(key: str) -> str | None
```

`<chat id>/<name>` of the chat upload at *key*, None for any other key.

It leaves out the project slug: a chat's message names the slug of upload time, also after the project was renamed.

**`DEFAULT_SANDBOX_SCOPE`** · `src/lib/storage/storage_namespace.py:35` · constant · ×2 files · ×3 uses

```python
DEFAULT_SANDBOX_SCOPE
```

**`Entry`** · `src/lib/storage/data_store.py:49-55` · class · ×2 files · ×7 uses

```python
class Entry
```

Listing item. `size` and `revision` are None for directories, `modified` (last write) is set for files where it is known.

**`MINERU`** · `src/lib/storage/storage_namespace.py:25` · constant · ×2 files · ×3 uses

```python
MINERU
```

**`MODEL`** · `src/lib/storage/storage_namespace.py:23` · constant · ×2 files · ×7 uses

```python
MODEL
```

**`PROJECT`** · `src/lib/storage/storage_namespace.py:16` · constant · ×2 files · ×6 uses

```python
PROJECT
```

**`PROJECTS_META`** · `src/lib/storage/storage_namespace.py:34` · constant · ×2 files · ×7 uses

```python
PROJECTS_META
```

**`PROJECT_JSON`** · `src/lib/storage/storage_namespace.py:31` · constant · ×2 files · ×4 uses

```python
PROJECT_JSON
```

**`UserSettings`** · `src/lib/storage/user_settings.py:39-57` · class · ×2 files · ×8 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

**`UserSettingsStore`** · `src/lib/storage/user_settings.py:73-93` · class · ×2 files · ×5 uses

```python
class UserSettingsStore
```

One user's settings.

**`WORKBENCH_CHATS`** · `src/lib/storage/storage_namespace.py:30` · constant · ×2 files · ×4 uses

```python
WORKBENCH_CHATS
```

**`architecture_prefix`** · `src/lib/storage/storage_namespace.py:90-92` · function · ×2 files · ×2 uses

```python
def architecture_prefix(slug: str) -> str
```

One LikeC4 workspace per project: its `.c4` sources plus `.likec4/` saved layouts.

**`chat_upload_prefix`** · `src/lib/storage/storage_namespace.py:95-100` · function · ×2 files · ×2 uses

```python
def chat_upload_prefix(chat_id: str, slug: str | None = None) -> str
```

Attachment prefix for a chat, project-scoped when *slug* is given.

**`create_text`** · `src/lib/storage/data_store.py:124-126` · function · ×2 files · ×2 uses

```python
def create_text(store: DataStore, key: str, content: str) -> Revision
```

Store new text at *key*, raising FileExistsError when the key is taken.

**`library_markdown`** · `src/lib/storage/storage_namespace.py:79-81` · function · ×2 files · ×4 uses

```python
def library_markdown(stem: str) -> str
```

MinerU markdown extracted from the library PDF with *stem*.

**`listen`** · `src/lib/storage/postgres_pool.py:45-52` · function · ×2 files · ×3 uses

```python
async def listen(pool: ConnectionPool, channel: str) -> AsyncIterator[AsyncIterator[str]]
```

Listen to *channel* of the pool's database on one dedicated connection; yields the payloads committed from now on.

**`overwrite_text`** · `src/lib/storage/data_store.py:143-144` · function · ×2 files · ×3 uses

```python
def overwrite_text(store: DataStore, key: str, content: str) -> Revision
```

**`parse_sandbox_key`** · `src/lib/storage/storage_namespace.py:162-167` · function · ×2 files · ×3 uses

```python
def parse_sandbox_key(key: str) -> SandboxKey | None
```

The parts of a sandbox manifest or run key, None for any other key.

**`project_document_prefix`** · `src/lib/storage/storage_namespace.py:53-54` · function · ×2 files · ×3 uses

```python
def project_document_prefix(slug: str) -> str
```

**`sandbox_scope`** · `src/lib/storage/storage_namespace.py:124-125` · function · ×2 files · ×2 uses

```python
def sandbox_scope(scope: str) -> str
```

**`upgrade`** · `src/lib/storage/db_schema.py:85-104` · function · ×2 files · ×2 uses

```python
def upgrade(url: str) -> list[str]
```

Apply each unapplied step in a single transaction.

**`ByteStore`** · `src/lib/storage/data_store.py:58-65` · class · ×1 files · ×1 uses

```python
class ByteStore(Protocol)
```

The key-addressed byte operations shared by the database store and a workspace directory.

**`DatabaseCopyError`** · `src/lib/storage/database_copy.py:60-61` · class · ×1 files · ×1 uses

```python
class DatabaseCopyError(RuntimeError)
```

A database could not be copied. The message is fit for the user.

**`EVENT_KEYS`** · `src/lib/storage/changes.py:19` · constant · ×1 files · ×1 uses

```python
EVENT_KEYS
```

**`MEMORY`** · `src/lib/storage/storage_namespace.py:22` · constant · ×1 files · ×1 uses

```python
MEMORY
```

**`META_JSON`** · `src/lib/storage/storage_namespace.py:33` · constant · ×1 files · ×1 uses

```python
META_JSON
```

**`PDF_ANNOTATION`** · `src/lib/storage/storage_namespace.py:27` · constant · ×1 files · ×5 uses

```python
PDF_ANNOTATION
```

**`StorageError`** · `src/lib/storage/data_store.py:21-22` · class · ×1 files · ×1 uses

```python
class StorageError(RuntimeError)
```

The configured persistent storage could not complete an operation.

**`WORKBENCH`** · `src/lib/storage/storage_namespace.py:28` · constant · ×1 files · ×1 uses

```python
WORKBENCH
```

**`chat_upload`** · `src/lib/storage/storage_namespace.py:107-108` · function · ×1 files · ×1 uses

```python
def chat_upload(chat_id: str, name: str, slug: str | None = None) -> str
```

**`close_postgres_pool`** · `src/lib/storage/postgres_pool.py:36-41` · function · ×1 files · ×1 uses

```python
def close_postgres_pool() -> None
```

Release database connections during backend shutdown.

**`copy_database`** · `src/lib/storage/database_copy.py:64-85` · function · ×1 files · ×1 uses

```python
def copy_database(source_url: str, name: str, without_rows: Sequence[str] = ()) -> None
```

Make database *name* on the server of *source_url* with the source's schema and rows, replacing one of that name.

- *without_rows* names tables (`table` or `schema.table`) that stay empty in the copy, with every table that
  references one of them by foreign key, directly or through others
- Blocks until done. `DatabaseCopyError` leaves no database *name*, except when the copy is refused before
  anything is created (unknown table, too little free space, no connection): an earlier one then stays

**`head_cursor`** · `src/lib/storage/changes.py:89-92` · function · ×1 files · ×1 uses

```python
def head_cursor(pool: ConnectionPool, user_id: UUID) -> int
```

Return this user's highest change sequence, 0 before their first change.

**`latest_changes`** · `src/lib/storage/changes.py:66-86` · function · ×1 files · ×1 uses

```python
def latest_changes(pool: ConnectionPool, user_id: UUID, since: int) -> list[dict]
```

Return this user's latest change per resource after `since`, oldest first, keyed by `EVENT_KEYS`.

- Clients reload by resource, so superseded rows add replay size and no information
- `UserScope.record` prunes them, this query still collapses rows a concurrent write left behind

**`library_images_prefix`** · `src/lib/storage/storage_namespace.py:84-86` · function · ×1 files · ×2 uses

```python
def library_images_prefix(stem: str) -> str
```

MinerU images extracted from the library PDF with *stem*.

**`pdf_annotations`** · `src/lib/storage/storage_namespace.py:177-179` · function · ×1 files · ×2 uses

```python
def pdf_annotations(sha256: str) -> str
```

Annotation canvas of a PDF, keyed by the SHA-256 of its bytes.

**`project_attachment_prefix`** · `src/lib/storage/storage_namespace.py:103-104` · function · ×1 files · ×1 uses

```python
def project_attachment_prefix(slug: str) -> str
```

**`project_dir`** · `src/lib/storage/storage_namespace.py:62-66` · function · ×1 files · ×5 uses

```python
def project_dir(slug: str) -> str
```

A project's directory of chats in the chat namespace. Rejects empty slugs and anything with a path separator.

**`project_document`** · `src/lib/storage/storage_namespace.py:49-50` · function · ×1 files · ×3 uses

```python
def project_document(slug: str, name: str) -> str
```

**`read_text_or`** · `src/lib/storage/data_store.py:129-134` · function · ×1 files · ×2 uses

```python
def read_text_or(store: DataStore, key: str, default: str | None = None) -> str | None
```

Text stored at *key*, or *default* when the key does not exist.

**`sandbox_active`** · `src/lib/storage/storage_namespace.py:132-133` · function · ×1 files · ×2 uses

```python
def sandbox_active(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

**`sandbox_manifest`** · `src/lib/storage/storage_namespace.py:144-145` · function · ×1 files · ×3 uses

```python
def sandbox_manifest(chat_id: str, manifest_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

**`sandbox_manifest_prefix`** · `src/lib/storage/storage_namespace.py:148-149` · function · ×1 files · ×1 uses

```python
def sandbox_manifest_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

**`sandbox_prefix`** · `src/lib/storage/storage_namespace.py:128-129` · function · ×1 files · ×1 uses

```python
def sandbox_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

**`sandbox_run`** · `src/lib/storage/storage_namespace.py:136-137` · function · ×1 files · ×2 uses

```python
def sandbox_run(chat_id: str, tool_call_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

**`sandbox_run_prefix`** · `src/lib/storage/storage_namespace.py:140-141` · function · ×1 files · ×1 uses

```python
def sandbox_run_prefix(chat_id: str, scope: str = DEFAULT_SANDBOX_SCOPE) -> str
```

**`write_text`** · `src/lib/storage/data_store.py:120-121` · function · ×1 files · ×3 uses

```python
def write_text(store: DataStore, key: str, content: str, *, expected: Revision | None = None) -> Revision
```
