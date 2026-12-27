# `src/lib/factory_client/factory_changes.py`

Watches the agent factory's state on disk and tells listeners what changed, so the interface need not poll.

The factory keeps its records as files written by other processes. The backend's change socket registers here and passes each notice on to the browser with its topics, which name the changed subjects, so that a view can read again only when its own changed. Reading the factory writes files as well, so changes no view shows are filtered out: they would make each read cause the next.

Consumes:
- The factory's state folder ~/.pi/agent/factory and the memory store ~/.pi/memory_store, including the wave folders its symlinks lead to
- The factory's file and folder names: they alone tell a runner's lock, another lock, a derived file, a session file and the topics of a change apart
- Contract change-topics: the table from changed paths to topics
- The markers `thread-activity/<session id>` and `thread-news/<session id>`, whose writes say an agent thread's session has news
- The watchfiles library for file system events; its first answer, a batch or an idle timeout, tells that the watch stands; it takes no further paths while running, collects events until closed and fails on a missing path

Provides:
- One callback per notice on the event loop, with the union of the topics of all changes in the window, or None when everything may have changed
- At most one notice per half-second window however many files change, agents' transcripts included
- One notice without topics per started watch, also when nothing changed: it covers what was written before the watch stood

Invariants:
- A path the topic table does not know makes the whole notice one without topics: a missing topic would freeze a view without any error
- The releases folder and symlinks leading outside the two roots must stay unwatched: they hold tens of thousands to millions of folders
- The run-facts folder stays unwatched while no view reads it: the factory records measurements there, and each notice makes open list views re-read
- Runner locks must stay noticed: a runner that ends removes its lock, which tells its end; one killed outright leaves the lock file as it was, which causes no notice
- Folders are watched one by one, not recursively, because a recursive watch follows every symlink below it
- A replaced watch is closed only after its successor stands and its pending events were read, else a folder created in between stays unwatched
- Folders that had no watch until a new one stood are scanned again after it stands
- The set later scans are compared with holds only folders the running watch was given: a deleted folder kept in it would never be watched again once re-created
- Listeners are added from the event loop

State:
- One watch thread per process, started with the first listener and stopped after the last
- The next notice's timer and the topics collected for it

Facts:
- A new folder or file of the factory home needs an entry in the topic table here, else each change of it makes every view read again
- A new kind of runner lock in the factory needs its name added here unless a runner pattern already matches it (<id>.runner.lock is matched in any folder), else its runner's end goes unnoticed
- A new file that factory reads write needs to be silent here, else open pages read in a loop
- A factory read that creates a new folder in the watched set on every run would loop the same way: each started watch notifies once
- A wave's topic holds only the first 8 characters of its id, as a wave home's path names no more
- Every part of a wave home's path that looks like a short wave id gives a topic: a tag segment of that shape only adds a wave topic too many
- A session file gives only its session's topic, also inside a wave home
- The lock of a running task or wave also gives the topic `release`, since whether a promotion may start depends on what runs
- The logs of promotions and land hooks are silent, no view shows them
- The hold files of pi-slots are silent, the queue markers in waiting/ are not: views show who waits, not who holds
- A core booking is one file whether it waits or holds, so its start and end are noticed too; the command sizes kept beside the bookings are silent
- The index files of tasks and waves that reads fill are silent, matched by their full path ending; the first creation of an index folder still causes one notice
- An added folder costs a scan of its subtree and the memory store's few folders, not a full scan; an added folder with nothing to watch (skipped, or a link leaving the roots) starts no new watch
- An add event for an already watched path starts a new watch: a folder deleted and created again has lost its watch
- Full scans happen at the start and after an OSError only, so a link retargeted or a link whose target is created later is not picked up until an event names it or a full scan
- A folder deleted between the existence filter and the watch's setup raises OSError: 5 s pause and a full scan
- Some folders are watched only to see a brainstorm log folder appear; changes in them are no notice
- With both roots missing, or after a watch failed with an OSError, the scan is tried again every 5 seconds
- A stopped watch can still post once; such late posts are dropped by comparing the event loop, unless a new listener has started a watch on the same loop by then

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
