# `src/lib/storage/postgres_data_store.py`

PostgreSQL implementation of the application DataStore contract.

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
| [`PostgresDataStore`](#interface-PostgresDataStore) | class | ×5 | ×8 | A document store permanently scoped to one authenticated user. | `src/lib/storage/postgres_data_store.py:28-349` |

<a id="interface-PostgresDataStore"></a>

**`PostgresDataStore`** · `src/lib/storage/postgres_data_store.py:28-349` · class · ×5 files · ×8 uses

```python
class PostgresDataStore
```

A document store permanently scoped to one authenticated user.
