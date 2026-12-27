# `src/lib/threads/factory_agents_migration.py`

One-time migration that hides the factory agents an older factory listed in a file, so they are not adopted as threads.

Consumes:
- The record <factory home>/agent-threads, one session id per line
- The engine's call that sets a thread's visibility

Provides:
- The recorded session ids, which the session sweep never adopts; None while the record cannot be read

Invariants:
- The record is removed only after every id is hidden or gone and it was not written to for 24 hours

State:
- In process memory: the ids already done and the last warned problem

Facts:
- A preview returns the ids but changes neither the engine nor the record
- The header names the condition for removing the module and everything that goes with it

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
