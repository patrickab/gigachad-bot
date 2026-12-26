# `src/lib/factory_sessions.py`

Background job that turns agent sessions started in the terminal into the owner's threads in the app.

Sessions of the Pi coding agent opened in a terminal belong to no app user, so the app would not show them. Every 30 seconds this job, started with the backend, assigns settled ones that no user owns to the configured owner. Sessions of the agent factory's agents are left out, and those the owner already got are hidden from his lists.

Consumes:
- The terminal session files under ~/.pi/agent/sessions
- The engine's answer about each session left to adopt
- The host-wide record of threads that backends created
- The factory's record `<factory home>/agent-threads` of its agents' session ids, one per line
- The configured owner login, matched against the users table
- Thread ownership records, whose adoption lets exactly one caller win per thread

Provides:
- Start and stop for the backend's lifetime, and a single sweep that answers how many sessions it adopted

Invariants:
- Sessions in the record of created threads are never adopted: development and production share one engine but not a database
- Sessions in the factory's record are never adopted; owned ones among them are hidden from lists but stay owned and readable by id
- An unreadable record of either kind means nothing is adopted or hidden in that round
- A session the engine serves under another id than its file's is never adopted
- Sweeps of several backend workers may overlap: each thread is still adopted and announced once
- No user is created and no other user is chosen when the owner does not resolve

State:
- The last warned problem is kept in memory so each reason is logged once until it is resolved

Facts:
- An already owned factory session is hidden only while its terminal session file exists
- The engine is asked only about session files that are neither registered nor in either record, one call each
- A session file the engine does not know is asked about again on every sweep; any other engine error ends the sweep before anything is adopted, after factory sessions were hidden
- Sessions younger than 60 seconds are not adopted, so a thread just being created or forked can register first
- A thread created before the record of created threads existed, or through a genai-host no backend drove, is adopted like a terminal session
- A failed sweep is logged and tried again at the next interval

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/factory_changes.py`](factory_changes.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ADOPTION_GRACE_SECONDS`](#interface-ADOPTION_GRACE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:54` |
| [`AGENT_THREADS_FILE`](#interface-AGENT_THREADS_FILE) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:52` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:51` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:49` |
| [`start`](#interface-start) | function | ×0 | ×0 | Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime. | `src/lib/factory_sessions.py:180-183` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/factory_sessions.py:186-192` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Makes every settled terminal session the engine knows and no user owns the owner's thread; the number adopted. | `src/lib/factory_sessions.py:117-148` |
| [`terminal_session_roots`](#interface-terminal_session_roots) | function | ×0 | ×0 | The live terminal Pi sessions the sweep adopts. | `src/lib/factory_sessions.py:62-64` |

<a id="interface-ADOPTION_GRACE_SECONDS"></a>

**`ADOPTION_GRACE_SECONDS`** · `src/lib/factory_sessions.py:54` · constant · ×0 files · ×0 uses

```python
ADOPTION_GRACE_SECONDS
```

<a id="interface-AGENT_THREADS_FILE"></a>

**`AGENT_THREADS_FILE`** · `src/lib/factory_sessions.py:52` · constant · ×0 files · ×0 uses

```python
AGENT_THREADS_FILE
```

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/factory_sessions.py:51` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/factory_sessions.py:49` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/factory_sessions.py:180-183` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool) -> None
```

Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/factory_sessions.py:186-192` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/factory_sessions.py:117-148` · function · ×0 files · ×0 uses

```python
async def sweep(pool: ConnectionPool) -> int
```

Makes every settled terminal session the engine knows and no user owns the owner's thread; the number adopted.

Factory agent sessions are left out, and those the owner already has are hidden from lists.

<a id="interface-terminal_session_roots"></a>

**`terminal_session_roots`** · `src/lib/factory_sessions.py:62-64` · function · ×0 files · ×0 uses

```python
def terminal_session_roots() -> tuple[Path, ...]
```

The live terminal Pi sessions the sweep adopts.
