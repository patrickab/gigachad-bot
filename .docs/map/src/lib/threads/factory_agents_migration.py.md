# `src/lib/threads/factory_agents_migration.py`

One-time migration, removable: hides the sessions named in the factory's old record `<factory home>/agent-threads`.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/factory_client/factory_changes.py`](../factory_client/factory_changes.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)

## Imported by

- [`src/lib/threads/factory_sessions.py`](factory_sessions.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AGENT_THREADS_FILE`](#interface-AGENT_THREADS_FILE) | constant | ×0 | ×0 |  | `src/lib/threads/factory_agents_migration.py:35` |
| [`QUIET_SECONDS`](#interface-QUIET_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/factory_agents_migration.py:36` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/factory_agents_migration.py:33` |
| [`migrate`](#interface-migrate) | function | ×0 | ×0 | Hide the recorded sessions in the engine; their ids, None while the record cannot be read. | `src/lib/threads/factory_agents_migration.py:44-57` |

<a id="interface-AGENT_THREADS_FILE"></a>

**`AGENT_THREADS_FILE`** · `src/lib/threads/factory_agents_migration.py:35` · constant · ×0 files · ×0 uses

```python
AGENT_THREADS_FILE
```

<a id="interface-QUIET_SECONDS"></a>

**`QUIET_SECONDS`** · `src/lib/threads/factory_agents_migration.py:36` · constant · ×0 files · ×0 uses

```python
QUIET_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/threads/factory_agents_migration.py:33` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-migrate"></a>

**`migrate`** · `src/lib/threads/factory_agents_migration.py:44-57` · function · ×0 files · ×0 uses

```python
async def migrate() -> set[str] | None
```

Hide the recorded sessions in the engine; their ids, None while the record cannot be read.
