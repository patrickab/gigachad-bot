# `src/lib/factory_sessions.py`

Factory agent sessions and terminal Pi sessions become engine threads: a background sweep imports each new one.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/pi_session_files.py`](pi_session_files.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ADOPTION_GRACE_SECONDS`](#interface-ADOPTION_GRACE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:89` |
| [`Announce`](#interface-Announce) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:94` |
| [`QUIET_SECONDS`](#interface-QUIET_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:87` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:86` |
| [`TERMINAL_SESSION_ROOTS`](#interface-TERMINAL_SESSION_ROOTS) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:110` |
| [`factory_roots`](#interface-factory_roots) | function | ×0 | ×0 | The factory's state folders, with renamed old ones (`factory-old-*`), whose sessions may predate the registry. | `src/lib/factory_sessions.py:113-115` |
| [`factory_sessions`](#interface-factory_sessions) | function | ×0 | ×0 | Each existing factory session file with its latest registry record (role, caller). | `src/lib/factory_sessions.py:118-139` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:84` |
| [`start`](#interface-start) | function | ×0 | ×0 | Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime; *announce* tells owners. | `src/lib/factory_sessions.py:429-433` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/factory_sessions.py:436-442` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Imports every quiet factory and terminal session not imported yet, oldest first; the number imported. | `src/lib/factory_sessions.py:297-318` |
| [`terminal_session_roots`](#interface-terminal_session_roots) | function | ×0 | ×0 | The live terminal Pi sessions the sweep imports; archived Pi and OMP sessions stay click-import rows. | `src/lib/factory_sessions.py:105-107` |

<a id="interface-ADOPTION_GRACE_SECONDS"></a>

**`ADOPTION_GRACE_SECONDS`** · `src/lib/factory_sessions.py:89` · constant · ×0 files · ×0 uses

```python
ADOPTION_GRACE_SECONDS
```

<a id="interface-Announce"></a>

**`Announce`** · `src/lib/factory_sessions.py:94` · constant · ×0 files · ×0 uses

```python
Announce
```

<a id="interface-QUIET_SECONDS"></a>

**`QUIET_SECONDS`** · `src/lib/factory_sessions.py:87` · constant · ×0 files · ×0 uses

```python
QUIET_SECONDS
```

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/factory_sessions.py:86` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-TERMINAL_SESSION_ROOTS"></a>

**`TERMINAL_SESSION_ROOTS`** · `src/lib/factory_sessions.py:110` · constant · ×0 files · ×0 uses

```python
TERMINAL_SESSION_ROOTS
```

<a id="interface-factory_roots"></a>

**`factory_roots`** · `src/lib/factory_sessions.py:113-115` · function · ×0 files · ×0 uses

```python
def factory_roots(agent_dir: Path = _AGENT_DIR) -> list[Path]
```

The factory's state folders, with renamed old ones (`factory-old-*`), whose sessions may predate the registry.

<a id="interface-factory_sessions"></a>

**`factory_sessions`** · `src/lib/factory_sessions.py:118-139` · function · ×0 files · ×0 uses

```python
def factory_sessions(agent_dir: Path = _AGENT_DIR) -> dict[Path, dict[str, Any]]
```

Each existing factory session file with its latest registry record (role, caller).

<a id="interface-log"></a>

**`log`** · `src/lib/factory_sessions.py:84` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/factory_sessions.py:429-433` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool, announce: Announce, is_import_enabled: bool) -> None
```

Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime; *announce* tells owners.

<a id="interface-stop"></a>

**`stop`** · `src/lib/factory_sessions.py:436-442` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/factory_sessions.py:297-318` · function · ×0 files · ×0 uses

```python
async def sweep(
    pool: ConnectionPool, agent_dir: Path = _AGENT_DIR, announce: Announce | None = None, *, is_import_enabled: bool = True
) -> int
```

Imports every quiet factory and terminal session not imported yet, oldest first; the number imported.

- Reads the harness catalog first; unreadable: does nothing
- An engine that does not import sessions: adopts instead (`_adopt_sessions`), the number adopted
- Otherwise only with *is_import_enabled*: the worker holding the lock then resyncs due imports where the engine
  resyncs (`_resync_imports`); every worker hands each changed import (`_changed_imports`) to *announce*

<a id="interface-terminal_session_roots"></a>

**`terminal_session_roots`** · `src/lib/factory_sessions.py:105-107` · function · ×0 files · ×0 uses

```python
def terminal_session_roots(agent_dir: Path = _AGENT_DIR) -> tuple[Path, ...]
```

The live terminal Pi sessions the sweep imports; archived Pi and OMP sessions stay click-import rows.
