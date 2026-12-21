# `src/lib/factory_sessions.py`

Factory agent sessions become engine threads, hidden from thread lists: a background sweep imports each new one.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/pi_session_files.py`](pi_session_files.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`QUIET_SECONDS`](#interface-QUIET_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:40` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:39` |
| [`factory_roots`](#interface-factory_roots) | function | ×0 | ×0 | The factory's state folders, with renamed old ones (`factory-old-*`), whose sessions may predate the registry. | `src/lib/factory_sessions.py:45-47` |
| [`factory_sessions`](#interface-factory_sessions) | function | ×0 | ×0 | Each existing factory session file with its latest registry record (role, caller). | `src/lib/factory_sessions.py:50-71` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/factory_sessions.py:37` |
| [`start`](#interface-start) | function | ×0 | ×0 | Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime. | `src/lib/factory_sessions.py:185-188` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/factory_sessions.py:191-197` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Imports every quiet factory session not imported yet, oldest first; the number imported. | `src/lib/factory_sessions.py:144-153` |

<a id="interface-QUIET_SECONDS"></a>

**`QUIET_SECONDS`** · `src/lib/factory_sessions.py:40` · constant · ×0 files · ×0 uses

```python
QUIET_SECONDS
```

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/factory_sessions.py:39` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-factory_roots"></a>

**`factory_roots`** · `src/lib/factory_sessions.py:45-47` · function · ×0 files · ×0 uses

```python
def factory_roots(agent_dir: Path = _AGENT_DIR) -> list[Path]
```

The factory's state folders, with renamed old ones (`factory-old-*`), whose sessions may predate the registry.

<a id="interface-factory_sessions"></a>

**`factory_sessions`** · `src/lib/factory_sessions.py:50-71` · function · ×0 files · ×0 uses

```python
def factory_sessions(agent_dir: Path = _AGENT_DIR) -> dict[Path, dict[str, Any]]
```

Each existing factory session file with its latest registry record (role, caller).

<a id="interface-log"></a>

**`log`** · `src/lib/factory_sessions.py:37` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/factory_sessions.py:185-188` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool) -> None
```

Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/factory_sessions.py:191-197` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/factory_sessions.py:144-153` · function · ×0 files · ×0 uses

```python
async def sweep(pool: ConnectionPool, agent_dir: Path = _AGENT_DIR) -> int
```

Imports every quiet factory session not imported yet, oldest first; the number imported.
