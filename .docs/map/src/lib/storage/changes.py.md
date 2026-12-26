# `src/lib/storage/changes.py`

Records what changed in each user's data, so that the user's other devices can catch up.

The stores of documents, canvases, assets and file roots write a row here in the transaction that changes a resource; a write to a file on disk is recorded after it. A device asks for everything after the last sequence number it saw and reloads the resources named. The module also defines the user scope (connection pool, user, acting device) that stores are built with.

Consumes:
- The `changes` table, whose sequence numbers order a user's changes by when they became visible
- The database trigger that gives each row its final sequence number at commit (db/schema/0039_change_commit_order.sql)

Provides:
- The latest change per resource after a cursor, oldest first
- The user's newest cursor, 0 before any change
- An escaped LIKE pattern for everything below a key, used for prefix queries

Invariants:
- The change row of a database change is written on that change's connection, so both commit together; a change to a file on disk gets its row in a transaction of its own afterwards
- Only the newest row per resource matters: the log is no history and older rows are deleted
- A transaction records changes of one user only: its commit locks that user's numbering, and two transactions with two users each can deadlock

Facts:
- The sequence number is provisional until commit: one read inside the writing transaction is replaced
- The numbering lock must not move into the recording call: a rename records first and locks assets later, an asset write does the reverse, so they would deadlock
- Pruning skips rows another transaction holds, so several rows per resource can exist and readers must still collapse them
- The version is empty for deletes, vacated rename sources, vault roots and files on disk
- The new key of a moved resource is recorded only when the caller passes it: renames within one folder do, project renames and moves to another folder do not, so other devices cannot follow those

## Directory

- [`src/lib/storage/`](../storage.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`scripts/compact_stored_data.py`](../../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/canvases.py`](../../backend/routes/canvases.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/share_links.py`](../../backend/routes/share_links.py.md)
- [`src/backend/routes/sync.py`](../../backend/routes/sync.py.md)
- [`src/lib/content/canvas_store.py`](../content/canvas_store.py.md)
- [`src/lib/content/project_rename.py`](../content/project_rename.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)
- [`src/lib/content/share_links.py`](../content/share_links.py.md)
- [`src/lib/host_files/disk_files.py`](../host_files/disk_files.py.md)
- [`src/lib/host_files/file_roots_repository.py`](../host_files/file_roots_repository.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)
- [`src/lib/storage/asset_store.py`](asset_store.py.md)
- [`src/lib/storage/postgres_data_store.py`](postgres_data_store.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UserScope`](#interface-UserScope) | class | ×14 | ×39 | One authenticated user (and the device acting for them) over the shared connection pool. | `src/lib/storage/changes.py:29-63` |
| [`like_prefix`](#interface-like_prefix) | function | ×2 | ×9 | LIKE pattern for descendants of *key* with wildcards escaped. Empty key matches everything. | `src/lib/storage/changes.py:22-25` |
| [`EVENT_KEYS`](#interface-EVENT_KEYS) | constant | ×1 | ×1 |  | `src/lib/storage/changes.py:19` |
| [`head_cursor`](#interface-head_cursor) | function | ×1 | ×1 | Return this user's highest change sequence, 0 before their first change. | `src/lib/storage/changes.py:89-92` |
| [`latest_changes`](#interface-latest_changes) | function | ×1 | ×1 | Return this user's latest change per resource after `since`, oldest first, keyed by `EVENT_KEYS`. | `src/lib/storage/changes.py:66-86` |

<a id="interface-UserScope"></a>

**`UserScope`** · `src/lib/storage/changes.py:29-63` · class · ×14 files · ×39 uses

```python
class UserScope
```

One authenticated user (and the device acting for them) over the shared connection pool.

<a id="interface-like_prefix"></a>

**`like_prefix`** · `src/lib/storage/changes.py:22-25` · function · ×2 files · ×9 uses

```python
def like_prefix(key: str) -> str
```

LIKE pattern for descendants of *key* with wildcards escaped. Empty key matches everything.

<a id="interface-EVENT_KEYS"></a>

**`EVENT_KEYS`** · `src/lib/storage/changes.py:19` · constant · ×1 files · ×1 uses

```python
EVENT_KEYS
```

<a id="interface-head_cursor"></a>

**`head_cursor`** · `src/lib/storage/changes.py:89-92` · function · ×1 files · ×1 uses

```python
def head_cursor(pool: ConnectionPool, user_id: UUID) -> int
```

Return this user's highest change sequence, 0 before their first change.

<a id="interface-latest_changes"></a>

**`latest_changes`** · `src/lib/storage/changes.py:66-86` · function · ×1 files · ×1 uses

```python
def latest_changes(pool: ConnectionPool, user_id: UUID, since: int) -> list[dict]
```

Return this user's latest change per resource after `since`, oldest first, keyed by `EVENT_KEYS`.

- Clients reload by resource, so superseded rows add replay size and no information
- `UserScope.record` prunes them, this query still collapses rows a concurrent write left behind
