# `src/lib/factory_client/factory_changes.py`

Watches the agent factory's state on disk and tells listeners what changed, so the interface need not poll

The factory keeps its records as files written by other processes. The backend's change socket registers here and passes each notice to the browser with topics naming the changed subjects. Reading the factory writes files too, so changes no view shows are filtered out, or each read would cause the next.

Consumes:
- The factory's state folder and the memory store, including the wave folders its symlinks lead to
- The factory's file and folder names, which alone give locks, derived files, session files and topics
- The watchfiles library

Provides:
- One callback per notice on the event loop with the union of the changed topics, or None when everything may have changed
- At most one notice per half-second window
- One notice without topics per started watch

Invariants:
- A path the topic table does not know makes the whole notice one without topics
- The releases, cache, run-facts and gate-progress folders and symlinks leading outside the two roots stay unwatched
- Runner locks must stay noticed: their removal tells a runner's end
- Folders are watched one by one, not recursively
- A replaced watch is closed only after its successor stands

State:
- One watch thread per process, from the first listener to the last
- The next notice's timer and its topics

Facts:
- A new entry of the factory home needs a topic here, else each change of it makes every view read again
- A new file that factory reads write must be silent here, else open pages read in a loop
- A wave's topic holds only the first 8 characters of its id
- Full scans happen at the start and after an OSError only

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/config.py`](../../config.py.md)

## Imported by

- [`src/backend/machine_samples.py`](../../backend/machine_samples.py.md)
- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)
- [`src/lib/factory_client/factory_agent_sessions.py`](factory_agent_sessions.py.md)
- [`src/lib/factory_client/factory_supervisors.py`](factory_supervisors.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](factory_workspaces.py.md)
- [`src/lib/threads/factory_agents_migration.py`](../threads/factory_agents_migration.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factory_home`](#interface-factory_home) | function | ×4 | ×6 | The factory's state folder in Pi's agent folder, resolved on every call. | `src/lib/factory_client/factory_changes.py:151-153` |
| [`FactoryChanges`](#interface-FactoryChanges) | class | ×1 | ×3 | The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop. | `src/lib/factory_client/factory_changes.py:308-429` |
| [`Topics`](#interface-Topics) | unknown | ×1 | ×1 |  | `src/lib/factory_client/factory_changes.py` |
| [`BATCH_MS`](#interface-BATCH_MS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_changes.py:65` |
| [`IDLE_ANSWER_MS`](#interface-IDLE_ANSWER_MS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_changes.py:67` |
| [`RETRY_SECONDS`](#interface-RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_changes.py:63` |
| [`WINDOW_SECONDS`](#interface-WINDOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_changes.py:61` |
| [`WatchSet`](#interface-WatchSet) | class | ×0 | ×0 | Real paths of the folders to watch. | `src/lib/factory_client/factory_changes.py:125-148` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_changes.py:59` |
| [`scan`](#interface-scan) | function | ×0 | ×0 | The folders to watch now, as real paths; a missing root contributes none. | `src/lib/factory_client/factory_changes.py:275-277` |
| [`scan_below`](#interface-scan_below) | function | ×0 | ×0 | The folders to watch at and below the real paths *starts*, and the memory store's own, which are few. | `src/lib/factory_client/factory_changes.py:265-272` |

<a id="interface-factory_home"></a>

**`factory_home`** · `src/lib/factory_client/factory_changes.py:151-153` · function · ×4 files · ×6 uses

```python
def factory_home() -> Path
```

The factory's state folder in Pi's agent folder, resolved on every call.

<a id="interface-FactoryChanges"></a>

**`FactoryChanges`** · `src/lib/factory_client/factory_changes.py:308-429` · class · ×1 files · ×3 uses

```python
class FactoryChanges
```

The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop.

<a id="interface-Topics"></a>

**`Topics`** · `src/lib/factory_client/factory_changes.py` · unknown · ×1 files · ×1 uses

<a id="interface-BATCH_MS"></a>

**`BATCH_MS`** · `src/lib/factory_client/factory_changes.py:65` · constant · ×0 files · ×0 uses

```python
BATCH_MS
```

<a id="interface-IDLE_ANSWER_MS"></a>

**`IDLE_ANSWER_MS`** · `src/lib/factory_client/factory_changes.py:67` · constant · ×0 files · ×0 uses

```python
IDLE_ANSWER_MS
```

<a id="interface-RETRY_SECONDS"></a>

**`RETRY_SECONDS`** · `src/lib/factory_client/factory_changes.py:63` · constant · ×0 files · ×0 uses

```python
RETRY_SECONDS
```

<a id="interface-WINDOW_SECONDS"></a>

**`WINDOW_SECONDS`** · `src/lib/factory_client/factory_changes.py:61` · constant · ×0 files · ×0 uses

```python
WINDOW_SECONDS
```

<a id="interface-WatchSet"></a>

**`WatchSet`** · `src/lib/factory_client/factory_changes.py:125-148` · class · ×0 files · ×0 uses

```python
class WatchSet
```

Real paths of the folders to watch.

- `reported`: a change of a file in one of them is a notice
- `structure`: watched only to see a brainstorm log folder appear, their own changes are no notice

<a id="interface-log"></a>

**`log`** · `src/lib/factory_client/factory_changes.py:59` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-scan"></a>

**`scan`** · `src/lib/factory_client/factory_changes.py:275-277` · function · ×0 files · ×0 uses

```python
def scan(factory_root: Path, store_root: Path) -> WatchSet
```

The folders to watch now, as real paths; a missing root contributes none.

<a id="interface-scan_below"></a>

**`scan_below`** · `src/lib/factory_client/factory_changes.py:265-272` · function · ×0 files · ×0 uses

```python
def scan_below(starts: Iterable[str], factory_root: Path, store_root: Path) -> WatchSet
```

The folders to watch at and below the real paths *starts*, and the memory store's own, which are few.
