# `src/lib/postgres_data_store.py`

PostgreSQL implementation of the application DataStore contract.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/data_store.py`](data_store.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/lib/learnharness_config.py`](learnharness_config.py.md)
- [`src/lib/references.py`](references.py.md)
- [`src/lib/share_links.py`](share_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PostgresDataStore`](#interface-PostgresDataStore) | class | ×4 | ×5 | A document store permanently scoped to one authenticated user. | `src/lib/postgres_data_store.py:27-304` |

<a id="interface-PostgresDataStore"></a>

**`PostgresDataStore`** · `src/lib/postgres_data_store.py:27-304` · class · ×4 files · ×5 uses

```python
class PostgresDataStore
```

A document store permanently scoped to one authenticated user.
