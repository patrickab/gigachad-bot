# `src/lib/storage/postgres_pool.py`

Provides the process's shared PostgreSQL connections, records slow statements and listens for notifications.

Consumes:
- The database URL from `db_schema.database_url`
- `perf.record` for statements and pool waits of 50 ms or more
- `GIGACHAD_PG_POOL_MIN_SIZE` (4) and `GIGACHAD_PG_POOL_MAX_SIZE` (10)

Provides:
- `get_postgres_pool` and `close_postgres_pool` for the one pool per process
- `listen`: the payloads of a `NOTIFY` channel over a connection of its own, outside the pool

Invariants:
- No value of a statement reaches a performance record: comments and strings are removed before verb and table are read

State:
- The pool in a module global

Facts:
- Timing `BEGIN`, `COMMIT` and savepoints overrides psycopg's private `_exec_command`, which a psycopg upgrade can break
- `listen` closes the notification generator before its connection, else closing can hang on the connection's lock
- The pool checks each connection, so one the server closed is replaced instead of failing the request

## Directory

- [`src/lib/storage/`](../storage.md)

## Imports

- [`src/lib/foundation/perf.py`](../foundation/perf.py.md)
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
- [`src/backend/routes/vault_access.py`](../../backend/routes/vault_access.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/backend/sync.py`](../../backend/sync.py.md)
- [`src/lib/threads/decisions.py`](../threads/decisions.py.md)
- [`src/lib/threads/repository_index.py`](../threads/repository_index.py.md)
- [`src/lib/threads/thread_owners.py`](../threads/thread_owners.py.md)
- [`src/lib/threads/thread_secrets.py`](../threads/thread_secrets.py.md)
- [`src/lib/threads/thread_tool_status.py`](../threads/thread_tool_status.py.md)
- [`src/lib/threads/thread_ui_parts.py`](../threads/thread_ui_parts.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_postgres_pool`](#interface-get_postgres_pool) | function | ×16 | ×64 |  | `src/lib/storage/postgres_pool.py:105-118` |
| [`listen`](#interface-listen) | function | ×6 | ×7 | The payloads sent to *channel* of the pool's database from now on, over a connection outside the pool. | `src/lib/storage/postgres_pool.py:129-137` |
| [`close_postgres_pool`](#interface-close_postgres_pool) | function | ×1 | ×1 |  | `src/lib/storage/postgres_pool.py:121-125` |
| [`COMMENTS_AND_STRINGS`](#interface-COMMENTS_AND_STRINGS) | constant | ×0 | ×0 |  | `src/lib/storage/postgres_pool.py:26` |
| [`SLOW_MILLISECONDS`](#interface-SLOW_MILLISECONDS) | constant | ×0 | ×0 |  | `src/lib/storage/postgres_pool.py:24` |
| [`TABLE`](#interface-TABLE) | constant | ×0 | ×0 |  | `src/lib/storage/postgres_pool.py:28-32` |
| [`VERB`](#interface-VERB) | constant | ×0 | ×0 |  | `src/lib/storage/postgres_pool.py:27` |

<a id="interface-get_postgres_pool"></a>

**`get_postgres_pool`** · `src/lib/storage/postgres_pool.py:105-118` · function · ×16 files · ×64 uses

```python
def get_postgres_pool() -> ConnectionPool
```

<a id="interface-listen"></a>

**`listen`** · `src/lib/storage/postgres_pool.py:129-137` · function · ×6 files · ×7 uses

```python
async def listen(pool: ConnectionPool, channel: str) -> AsyncIterator[AsyncIterator[str]]
```

The payloads sent to *channel* of the pool's database from now on, over a connection outside the pool.

<a id="interface-close_postgres_pool"></a>

**`close_postgres_pool`** · `src/lib/storage/postgres_pool.py:121-125` · function · ×1 files · ×1 uses

```python
def close_postgres_pool() -> None
```

<a id="interface-COMMENTS_AND_STRINGS"></a>

**`COMMENTS_AND_STRINGS`** · `src/lib/storage/postgres_pool.py:26` · constant · ×0 files · ×0 uses

```python
COMMENTS_AND_STRINGS
```

<a id="interface-SLOW_MILLISECONDS"></a>

**`SLOW_MILLISECONDS`** · `src/lib/storage/postgres_pool.py:24` · constant · ×0 files · ×0 uses

```python
SLOW_MILLISECONDS
```

<a id="interface-TABLE"></a>

**`TABLE`** · `src/lib/storage/postgres_pool.py:28-32` · constant · ×0 files · ×0 uses

```python
TABLE
```

<a id="interface-VERB"></a>

**`VERB`** · `src/lib/storage/postgres_pool.py:27` · constant · ×0 files · ×0 uses

```python
VERB
```
