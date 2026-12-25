# `src/lib/postgres_data_store.py`

Stores a user's documents in PostgreSQL behind the app's file-like storage interface

The app addresses documents by path-like keys through a storage contract, and this is its database implementation. Each store is bound to one user: the signed-in one, or the owner of a share link a guest opened. Writes are versioned so that two devices editing the same document are noticed, and each write is entered in the change log.

Consumes:
- The `documents` table, whose `sha256` column the database itself maintains
- A user scope giving the connection, the user id and the change log
- Key validation and error types of the storage contract

Provides:
- Optimistic locking: a write or a delete in a batch with an expected revision raises `StorageConflictError` when the stored version moved on
- Several writes and deletes applied in one transaction
- Size, hash and byte ranges without loading the whole content
- A cache of derived metadata per document, answered only while it belongs to the current content
- Creating a document only when its key is free: the insert itself decides, so of two creations at once one is refused

Invariants:
- Every query filters by the scope's user id: that is the separation between users
- Every change of content records a change in the same transaction; filling the metadata cache does neither that nor a version bump
- Metadata carries the version it was written for, so any writer that ignores the column retires it by raising the version

Facts:
- A write without an expected revision overwrites whatever is there, a directory entry included; a creation and a write expecting `ABSENT` refuse a taken key
- A new document starts at version 1, except one written as the continuation of a moved document: it starts one above the version that had
- Directories can be implicit, existing only through their descendants, so listings synthesise missing parents
- Deleting a key that does not exist without an expected revision raises nothing and still records a delete; a non-recursive delete of a key with children raises
- Metadata that JSONB would not return unchanged (floats, NUL characters, nested keys in another order) is silently not stored
- Late metadata is matched by content hash, not version, so it never lands on newer content

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/data_store.py`](data_store.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/lib/references.py`](references.py.md)
- [`src/lib/settings_sync.py`](settings_sync.py.md)
- [`src/lib/share_links.py`](share_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PostgresDataStore`](#interface-PostgresDataStore) | class | ×4 | ×7 | A document store permanently scoped to one authenticated user. | `src/lib/postgres_data_store.py:28-349` |

<a id="interface-PostgresDataStore"></a>

**`PostgresDataStore`** · `src/lib/postgres_data_store.py:28-349` · class · ×4 files · ×7 uses

```python
class PostgresDataStore
```

A document store permanently scoped to one authenticated user.
