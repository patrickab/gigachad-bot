# `src/lib/postgres_pool.py`

The process-wide PostgreSQL connection pool.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/db_schema.py`](db_schema.py.md)

## Imported by

- [`src/backend/identity.py`](../backend/identity.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/projects.py`](../backend/routes/projects.py.md)
- [`src/backend/routes/share_links.py`](../backend/routes/share_links.py.md)
- [`src/backend/routes/sync.py`](../backend/routes/sync.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/decision_asks.py`](decision_asks.py.md)
- [`src/lib/repository_index.py`](repository_index.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_postgres_pool`](#interface-get_postgres_pool) | function | ×10 | ×38 | Return the process-wide connection pool for Postgres storage. | `src/lib/postgres_pool.py:14-26` |
| [`close_postgres_pool`](#interface-close_postgres_pool) | function | ×1 | ×1 | Release database connections during backend shutdown. | `src/lib/postgres_pool.py:29-34` |

<a id="interface-get_postgres_pool"></a>

**`get_postgres_pool`** · `src/lib/postgres_pool.py:14-26` · function · ×10 files · ×38 uses

```python
def get_postgres_pool() -> ConnectionPool
```

Return the process-wide connection pool for Postgres storage.

<a id="interface-close_postgres_pool"></a>

**`close_postgres_pool`** · `src/lib/postgres_pool.py:29-34` · function · ×1 files · ×1 uses

```python
def close_postgres_pool() -> None
```

Release database connections during backend shutdown.
