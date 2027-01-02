# `src/lib/storage/changes.py`

Records what changed in each user's data, so that the user's other devices can catch up.

The stores of documents, canvases, assets, file roots and user settings write a row here in the transaction that changes a resource; a write to a file on disk is recorded after it. A device (one loaded page of the app) asks for everything after the last sequence number it saw and reloads the resources named. The module also defines the user scope (connection pool, user, acting device) that stores are built with.

Consumes:
- The `changes` table, whose sequence numbers order a user's changes by when they became visible
- The database trigger that gives each row its final sequence number at commit (db/schema/0057_schema.sql)

Provides:
- The latest change per resource after a cursor, oldest first
- The user's newest cursor, 0 before any change
- A notice to every backend worker about a change that devices do not sync, such as a share link
- An escaped LIKE pattern for everything below a key, used for prefix queries

Invariants:
- The change row of a database change is written on that change's connection, so both commit together; a change to a file on disk gets its row in a transaction of its own afterwards
- Only the newest row per resource matters: the log is no history and older rows are deleted
- A transaction records changes of one user only: its commit locks that user's numbering, and two transactions with two users each can deadlock

Facts:
- The sequence number is provisional until commit: one read inside the writing transaction is replaced
- A notice without a change row carries sequence number 0, below every cursor, so the sync streams pass over it
- The numbering lock must not move into the recording call: a rename records first and locks assets later, an asset write does the reverse, so they would deadlock
- Pruning skips rows another transaction holds, so several rows per resource can exist and readers must still collapse them
- The version is empty for deletes, vacated rename sources, vault roots, user settings and files on disk
- The new key of a moved resource is recorded only when the caller passes it: renames within one folder do, project renames and moves to another folder do not, so other devices cannot follow those
- A new resource kind needs a schema step that widens the table's check (db/schema/0071_setting_changes_sync.sql)

## Directory

- [`src/lib/storage/`](../storage.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/routes/canvases.py`](../../backend/routes/canvases.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/share_links.py`](../../backend/routes/share_links.py.md)
- [`src/backend/routes/sync.py`](../../backend/routes/sync.py.md)
- [`src/backend/sync.py`](../../backend/sync.py.md)
- [`src/lib/content/canvas_store.py`](../content/canvas_store.py.md)
- [`src/lib/content/project_rename.py`](../content/project_rename.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)
- [`src/lib/content/share_links.py`](../content/share_links.py.md)
- [`src/lib/host_files/disk_files.py`](../host_files/disk_files.py.md)
- [`src/lib/host_files/file_roots_repository.py`](../host_files/file_roots_repository.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)
- [`src/lib/storage/asset_store.py`](asset_store.py.md)
- [`src/lib/storage/postgres_data_store.py`](postgres_data_store.py.md)
- [`src/lib/storage/user_settings.py`](user_settings.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UserScope`](#interface-UserScope) | class | ×14 | ×40 | The user, and the device (one loaded page) they act from, that database access is limited to. | `src/lib/storage/changes.py:28-69` |
| [`like_prefix`](#interface-like_prefix) | function | ×2 | ×9 | The LIKE pattern (escape character backslash) of all keys below *key*. An empty *key* matches everything. | `src/lib/storage/changes.py:21-24` |
| [`CHANNEL`](#interface-CHANNEL) | constant | ×1 | ×1 |  | `src/lib/storage/changes.py:17` |
| [`EVENT_KEYS`](#interface-EVENT_KEYS) | constant | ×1 | ×1 |  | `src/lib/storage/changes.py:18` |
| [`head_cursor`](#interface-head_cursor) | function | ×1 | ×1 | The user's highest sequence number, 0 before their first change. | `src/lib/storage/changes.py:91-94` |
| [`latest_changes`](#interface-latest_changes) | function | ×1 | ×1 | The user's latest change per resource after the sequence number *since*, oldest first, keyed by `EVENT_KEYS`. | `src/lib/storage/changes.py:72-88` |

<a id="interface-UserScope"></a>

**`UserScope`** · `src/lib/storage/changes.py:28-69` · class · ×14 files · ×40 uses

```python
class UserScope
```

The user, and the device (one loaded page) they act from, that database access is limited to.

<a id="interface-like_prefix"></a>

**`like_prefix`** · `src/lib/storage/changes.py:21-24` · function · ×2 files · ×9 uses

```python
def like_prefix(key: str) -> str
```

The LIKE pattern (escape character backslash) of all keys below *key*. An empty *key* matches everything.

<a id="interface-CHANNEL"></a>

**`CHANNEL`** · `src/lib/storage/changes.py:17` · constant · ×1 files · ×1 uses

```python
CHANNEL
```

<a id="interface-EVENT_KEYS"></a>

**`EVENT_KEYS`** · `src/lib/storage/changes.py:18` · constant · ×1 files · ×1 uses

```python
EVENT_KEYS
```

<a id="interface-head_cursor"></a>

**`head_cursor`** · `src/lib/storage/changes.py:91-94` · function · ×1 files · ×1 uses

```python
def head_cursor(pool: ConnectionPool, user_id: UUID) -> int
```

The user's highest sequence number, 0 before their first change.

<a id="interface-latest_changes"></a>

**`latest_changes`** · `src/lib/storage/changes.py:72-88` · function · ×1 files · ×1 uses

```python
def latest_changes(pool: ConnectionPool, user_id: UUID, since: int) -> list[dict]
```

The user's latest change per resource after the sequence number *since*, oldest first, keyed by `EVENT_KEYS`.
