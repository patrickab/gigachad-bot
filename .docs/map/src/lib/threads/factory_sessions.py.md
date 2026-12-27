# `src/lib/threads/factory_sessions.py`

A background sweep that makes terminal Pi sessions threads of the owner, so they show in the app.

A session started with Pi in a terminal is in no user's thread list until someone owns it. The backend runs the sweep in every worker; it leaves out the sessions of factory agents, which the factory creates hidden in the engine.

Consumes:
- Terminal session files under the Pi agent directory's `sessions`
- The engine, asked per candidate session for its creation time and visibility
- The record of thread ids the host's backends created
- The factory agent sessions of the old record, from `factory_agents_migration`, which each round runs first
- The configured owner login

Provides:
- Adoption of settled sessions nobody owns, 60 seconds after their creation at the earliest, never of one the engine calls hidden

Invariants:
- An engine-created thread is not adopted when the record of created threads names it: development and production share the engine but not the database
- While the record of created threads or the factory's old record cannot be read, nothing is adopted
- The migration runs in every round, also while no owner resolves
- The grace counts from the round's start, so a slow round does not adopt a session recorded after it read the records

State:
- The ids the engine called hidden, in memory per process, never asked for again

Facts:
- A hidden session made listed later is adopted only after the backend's next start
- An engine thread a backend creates but never registers is missing from the record of created threads, so this sweep would adopt it unless it is hidden
- With no owner login, or no user for it yet, nothing is adopted and the reason is warned once

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/factory_agents_migration.py`](factory_agents_migration.py.md)
- [`src/lib/threads/thread_imports.py`](thread_imports.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ADOPTION_GRACE_SECONDS`](#interface-ADOPTION_GRACE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/factory_sessions.py:54` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/factory_sessions.py:52` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/factory_sessions.py:50` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Makes every settled, listed terminal session the engine knows and no user owns the owner's thread; the number adopted. | `src/lib/threads/factory_sessions.py:103-126` |
| [`sweep_forever`](#interface-sweep_forever) | function | ×0 | ×0 |  | `src/lib/threads/factory_sessions.py:147-148` |
| [`terminal_session_roots`](#interface-terminal_session_roots) | function | ×0 | ×0 | The live terminal Pi sessions the sweep adopts. | `src/lib/threads/factory_sessions.py:64-66` |

<a id="interface-ADOPTION_GRACE_SECONDS"></a>

**`ADOPTION_GRACE_SECONDS`** · `src/lib/threads/factory_sessions.py:54` · constant · ×0 files · ×0 uses

```python
ADOPTION_GRACE_SECONDS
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

**`sweep`** · `src/lib/threads/factory_sessions.py:103-126` · function · ×0 files · ×0 uses

```python
async def sweep(pool: ConnectionPool) -> int
```

Makes every settled, listed terminal session the engine knows and no user owns the owner's thread; the number adopted.

<a id="interface-sweep_forever"></a>

**`sweep_forever`** · `src/lib/threads/factory_sessions.py:147-148` · function · ×0 files · ×0 uses

```python
async def sweep_forever(pool: ConnectionPool) -> None
```

<a id="interface-terminal_session_roots"></a>

**`terminal_session_roots`** · `src/lib/threads/factory_sessions.py:64-66` · function · ×0 files · ×0 uses

```python
def terminal_session_roots() -> tuple[Path, ...]
```

The live terminal Pi sessions the sweep adopts.
