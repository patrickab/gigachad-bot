# `src/lib/storage/postgres_data_store.py`

Keeps a user's documents as rows in PostgreSQL, behind the app's storage interface.

Consumes:
- A connection scoped to one user

Provides:
- Reading one or many documents, byte ranges, listings, stored metadata, hashes and guarded writes and deletes

Invariants:
- Every statement is limited to the scope's user

Facts:
- A recursive listing matches keys by prefix and reads no content bytes beyond their length

## Directory

- [`src/lib/storage/`](../storage.md)

## Imports

- [`src/lib/storage/changes.py`](changes.py.md)
- [`src/lib/storage/data_store.py`](data_store.py.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)
- [`src/lib/content/share_links.py`](../content/share_links.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PostgresDataStore`](#interface-PostgresDataStore) | class | ×5 | ×8 | One user's files. Every write and delete is logged for the user's devices. | `src/lib/storage/postgres_data_store.py:28-336` |

<a id="interface-PostgresDataStore"></a>

**`PostgresDataStore`** · `src/lib/storage/postgres_data_store.py:28-336` · class · ×5 files · ×8 uses

```python
class PostgresDataStore
```

One user's files. Every write and delete is logged for the user's devices.
