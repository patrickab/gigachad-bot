# `src/lib/postgres_pool.py`

Keeps the pool of PostgreSQL connections a backend process shares, and listens to notification channels beside it

Consumes:
- The database URL from the schema module
- `GIGACHAD_PG_POOL_MIN_SIZE` (default 4) and `GIGACHAD_PG_POOL_MAX_SIZE` (default 10)

Provides:
- Listening to one NOTIFY channel on a connection of its own, ready once entered
- The shared pool, created on first use
- Closing at backend shutdown, after which the next use creates a new pool

Invariants:
- Pooled connections are not in autocommit: several writers in `src/lib/thread_workspaces.py` run more than one statement, or `FOR UPDATE`, without an explicit transaction and rely on the implicit one

State:
- One pool per process, in a module variable: every backend worker has its own, so the size limits count per worker

Facts:
- The notification iterator is closed before its connection, else closing hangs on the connection's lock
- Connections are checked before they are handed out, so one the server closed (restart, dropped database) is replaced instead of failing the request
- The size variables are read only when the pool is created
- LISTEN connections are opened beside the pool and do not count against its limit

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/db_schema.py`](db_schema.py.md)

## Imported by

- [`src/backend/identity.py`](../backend/identity.py.md)
- [`src/backend/routes/config.py`](../backend/routes/config.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/machines.py`](../backend/routes/machines.py.md)
- [`src/backend/routes/models.py`](../backend/routes/models.py.md)
- [`src/backend/routes/projects.py`](../backend/routes/projects.py.md)
- [`src/backend/routes/share_links.py`](../backend/routes/share_links.py.md)
- [`src/backend/routes/sync.py`](../backend/routes/sync.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/decision_asks.py`](decision_asks.py.md)
- [`src/lib/repository_index.py`](repository_index.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)
- [`src/lib/thread_tool_status.py`](thread_tool_status.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_postgres_pool`](#interface-get_postgres_pool) | function | ×13 | ×54 | Return the process-wide connection pool for Postgres storage. | `src/lib/postgres_pool.py:21-33` |
| [`listen`](#interface-listen) | function | ×2 | ×3 | Listen to *channel* of the pool's database on one dedicated connection; yields the payloads committed from now on. | `src/lib/postgres_pool.py:45-52` |
| [`close_postgres_pool`](#interface-close_postgres_pool) | function | ×1 | ×1 | Release database connections during backend shutdown. | `src/lib/postgres_pool.py:36-41` |

<a id="interface-get_postgres_pool"></a>

**`get_postgres_pool`** · `src/lib/postgres_pool.py:21-33` · function · ×13 files · ×54 uses

```python
def get_postgres_pool() -> ConnectionPool
```

Return the process-wide connection pool for Postgres storage.

<a id="interface-listen"></a>

**`listen`** · `src/lib/postgres_pool.py:45-52` · function · ×2 files · ×3 uses

```python
async def listen(pool: ConnectionPool, channel: str) -> AsyncIterator[AsyncIterator[str]]
```

Listen to *channel* of the pool's database on one dedicated connection; yields the payloads committed from now on.

<a id="interface-close_postgres_pool"></a>

**`close_postgres_pool`** · `src/lib/postgres_pool.py:36-41` · function · ×1 files · ×1 uses

```python
def close_postgres_pool() -> None
```

Release database connections during backend shutdown.
