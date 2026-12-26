# `src/lib/storage/postgres_pool.py`

The process-wide PostgreSQL connection pool, and listening to a NOTIFY channel on a connection outside it.

## Directory

- [`src/lib/storage/`](../storage.md)

## Imports

- [`src/lib/storage/db_schema.py`](db_schema.py.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/identity.py`](../../backend/identity.py.md)
- [`src/backend/routes/config.py`](../../backend/routes/config.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/logins.py`](../../backend/routes/logins.py.md)
- [`src/backend/routes/machines.py`](../../backend/routes/machines.py.md)
- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/backend/routes/projects.py`](../../backend/routes/projects.py.md)
- [`src/backend/routes/share_links.py`](../../backend/routes/share_links.py.md)
- [`src/backend/routes/sync.py`](../../backend/routes/sync.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/threads/decision_asks.py`](../threads/decision_asks.py.md)
- [`src/lib/threads/repository_index.py`](../threads/repository_index.py.md)
- [`src/lib/threads/thread_owners.py`](../threads/thread_owners.py.md)
- [`src/lib/threads/thread_tool_status.py`](../threads/thread_tool_status.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_postgres_pool`](#interface-get_postgres_pool) | function | ×15 | ×51 | Return the process-wide connection pool for Postgres storage. | `src/lib/storage/postgres_pool.py:21-33` |
| [`listen`](#interface-listen) | function | ×2 | ×3 | Listen to *channel* of the pool's database on one dedicated connection; yields the payloads committed from now on. | `src/lib/storage/postgres_pool.py:45-52` |
| [`close_postgres_pool`](#interface-close_postgres_pool) | function | ×1 | ×1 | Release database connections during backend shutdown. | `src/lib/storage/postgres_pool.py:36-41` |

<a id="interface-get_postgres_pool"></a>

**`get_postgres_pool`** · `src/lib/storage/postgres_pool.py:21-33` · function · ×15 files · ×51 uses

```python
def get_postgres_pool() -> ConnectionPool
```

Return the process-wide connection pool for Postgres storage.

<a id="interface-listen"></a>

**`listen`** · `src/lib/storage/postgres_pool.py:45-52` · function · ×2 files · ×3 uses

```python
async def listen(pool: ConnectionPool, channel: str) -> AsyncIterator[AsyncIterator[str]]
```

Listen to *channel* of the pool's database on one dedicated connection; yields the payloads committed from now on.

<a id="interface-close_postgres_pool"></a>

**`close_postgres_pool`** · `src/lib/storage/postgres_pool.py:36-41` · function · ×1 files · ×1 uses

```python
def close_postgres_pool() -> None
```

Release database connections during backend shutdown.
