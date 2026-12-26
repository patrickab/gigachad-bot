# `src/lib/threads/factory_sessions.py`

A background sweep that makes terminal Pi sessions threads of the owner, so they show in the app.

Consumes:
- Session files on disk, the engine, and the records of created and factory agent threads

Provides:
- Adoption of settled sessions nobody owns, after a 60 second grace

Facts:
- An engine thread a backend creates but never registers is missing from the record of created threads, so this sweep would adopt it

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/factory_client/factory_changes.py`](../factory_client/factory_changes.py.md)
- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/thread_imports.py`](thread_imports.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ADOPTION_GRACE_SECONDS`](#interface-ADOPTION_GRACE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/factory_sessions.py:55` |
| [`AGENT_THREADS_FILE`](#interface-AGENT_THREADS_FILE) | constant | ×0 | ×0 |  | `src/lib/threads/factory_sessions.py:53` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/factory_sessions.py:52` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/factory_sessions.py:50` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Makes every settled terminal session the engine knows and no user owns the owner's thread; the number adopted. | `src/lib/threads/factory_sessions.py:118-151` |
| [`sweep_forever`](#interface-sweep_forever) | function | ×0 | ×0 |  | `src/lib/threads/factory_sessions.py:170-171` |
| [`terminal_session_roots`](#interface-terminal_session_roots) | function | ×0 | ×0 | The live terminal Pi sessions the sweep adopts. | `src/lib/threads/factory_sessions.py:63-65` |

<a id="interface-ADOPTION_GRACE_SECONDS"></a>

**`ADOPTION_GRACE_SECONDS`** · `src/lib/threads/factory_sessions.py:55` · constant · ×0 files · ×0 uses

```python
ADOPTION_GRACE_SECONDS
```

<a id="interface-AGENT_THREADS_FILE"></a>

**`AGENT_THREADS_FILE`** · `src/lib/threads/factory_sessions.py:53` · constant · ×0 files · ×0 uses

```python
AGENT_THREADS_FILE
```

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/threads/factory_sessions.py:52` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/threads/factory_sessions.py:50` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/threads/factory_sessions.py:118-151` · function · ×0 files · ×0 uses

```python
async def sweep(pool: ConnectionPool) -> int
```

Makes every settled terminal session the engine knows and no user owns the owner's thread; the number adopted.

Factory agent sessions are left out, and those the owner already has are hidden from lists.

<a id="interface-sweep_forever"></a>

**`sweep_forever`** · `src/lib/threads/factory_sessions.py:170-171` · function · ×0 files · ×0 uses

```python
async def sweep_forever(pool: ConnectionPool) -> None
```

<a id="interface-terminal_session_roots"></a>

**`terminal_session_roots`** · `src/lib/threads/factory_sessions.py:63-65` · function · ×0 files · ×0 uses

```python
def terminal_session_roots() -> tuple[Path, ...]
```

The live terminal Pi sessions the sweep adopts.
