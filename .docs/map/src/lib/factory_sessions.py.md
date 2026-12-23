# `src/lib/factory_sessions.py`

Background sweep that adopts settled terminal Pi sessions the engine lists as threads of the owner login's user.

Runs in every backend worker from the lifespan every 30 s; one worker adopts at a time. It never imports or resyncs a session file and never reads the harness catalog.

Consumes:
- engine.list_sessions
- thread_imports.terminal_sessions (live ~/.pi/agent/sessions, engine files left out)
- thread_owners: ThreadOwners.adopt/registered, created_thread_ids
- config.session_owner_login

Provides:
- start(pool, announce) / stop() for the backend lifespan
- sweep(pool, agent_dir, announce) -> number adopted

Invariants:
- Adopts only engine-listed terminal sessions that no user owns, are not in the created-threads record and were created more than ADOPTION_GRACE_SECONDS ago
- Without a resolving owner login or a readable created-threads record it adopts nothing and warns once per reason
- One worker adopts at a time (pg advisory lock)

State:
- _warned_owner_problem, _warned_record_problem (warn-once markers, per process)

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ADOPTION_GRACE_SECONDS`](#interface-ADOPTION_GRACE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:45` |
| [`Announce`](#interface-Announce) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:50` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:43` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:41` |
| [`start`](#interface-start) | function | ×0 | ×0 | Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime; *announce* tells owners. | `src/lib/factory_sessions.py:152-155` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/factory_sessions.py:158-164` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Adopts every settled terminal session the engine lists and no user owns (`_adopt_sessions`); the number adopted. | `src/lib/factory_sessions.py:81-93` |
| [`terminal_session_roots`](#interface-terminal_session_roots) | function | ×0 | ×0 | The live terminal Pi sessions the sweep adopts. | `src/lib/factory_sessions.py:57-59` |

<a id="interface-ADOPTION_GRACE_SECONDS"></a>

**`ADOPTION_GRACE_SECONDS`** · `src/lib/factory_sessions.py:45` · constant · ×0 files · ×0 uses

```python
ADOPTION_GRACE_SECONDS
```

<a id="interface-Announce"></a>

**`Announce`** · `src/lib/factory_sessions.py:50` · constant · ×0 files · ×0 uses

```python
Announce
```

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/factory_sessions.py:43` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/factory_sessions.py:41` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/factory_sessions.py:152-155` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool, announce: Announce) -> None
```

Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime; *announce* tells owners.

<a id="interface-stop"></a>

**`stop`** · `src/lib/factory_sessions.py:158-164` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/factory_sessions.py:81-93` · function · ×0 files · ×0 uses

```python
async def sweep(pool: ConnectionPool, agent_dir: Path = _AGENT_DIR, announce: Announce | None = None) -> int
```

Adopts every settled terminal session the engine lists and no user owns (`_adopt_sessions`); the number adopted.

0 without adopting while another worker holds the sweep lock.

<a id="interface-terminal_session_roots"></a>

**`terminal_session_roots`** · `src/lib/factory_sessions.py:57-59` · function · ×0 files · ×0 uses

```python
def terminal_session_roots(agent_dir: Path = _AGENT_DIR) -> tuple[Path, ...]
```

The live terminal Pi sessions the sweep adopts.
