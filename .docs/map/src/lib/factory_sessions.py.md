# `src/lib/factory_sessions.py`

Background job that turns agent sessions started in the terminal into the owner's threads in the app.

Sessions of the Pi coding agent opened in a terminal belong to no app user, so the app would not show them. Every 30 seconds this job, started with the backend, looks for settled ones on disk that no user owns, asks the engine about each, assigns them to the configured owner and announces them to the owner's open pages.

Consumes:
- The terminal session files under ~/.pi/agent/sessions
- The engine's answer about each session left to adopt
- The host-wide record of threads that backends created
- The configured owner login, matched against the users table

Provides:
- Start and stop for the backend's lifetime, and a single sweep that answers how many sessions it adopted

Invariants:
- Threads the engine created for a backend are never adopted: development and production share one engine but not a database, so an unowned one can belong to the other instance's user
- A session the engine serves under another id than its file's (moved from the retired engine) is never adopted: the app already shows it under its old thread id
- An unreadable record of created threads means nothing is adopted in that round
- Only one backend worker sweeps at a time, by a Postgres advisory lock
- No user is created and no other user is chosen when the owner does not resolve

State:
- The last warned problem is kept in memory so each reason is logged once until it is resolved

Facts:
- The engine is asked only about session files that are neither registered nor recorded as created, one call each; a sweep with none makes no engine call
- A session file the engine does not know is asked about again on every sweep and does not fail it; any other engine error ends the sweep before anything is adopted
- Sessions younger than 60 seconds are skipped, so a thread just being created or forked can register first
- A thread created before the record existed, or through a genai-host no backend drove, is adopted like a terminal session
- A sweep keeps one pooled database connection, in an open transaction, for its whole duration to hold the lock
- Taking that connection and the lock and unlock queries run on the event loop, so a waiting pool blocks it
- The lock is free again after each sweep, so every worker still runs its own sweep per interval
- A failed sweep is logged and tried again at the next interval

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
