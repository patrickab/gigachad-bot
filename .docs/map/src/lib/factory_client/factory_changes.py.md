# `src/lib/factory_client/factory_changes.py`

Watches the agent factory's state on disk and notifies listeners when it changes, so the interface need not poll.

The factory keeps its records as files written by other processes. The backend's change socket registers here, and the factory board, the task view and the factory panel re-read their lists after notices while they are visible, resting at least two seconds between two reads. Reading the factory writes files as well, so changes no view shows are filtered out: they would make each read cause the next.

Consumes:
- The factory's state folder ~/.pi/agent/factory and the memory store ~/.pi/memory_store, including the wave folders its symlinks lead to
- The factory's file names: they alone tell a runner's lock, another lock, a derived file and a session transcript apart
- The watchfiles library for file system events; its first answer, a batch or an idle timeout, tells that the watch stands; it takes no further paths while running, collects events until closed and fails on a missing path

Provides:
- One callback per notice on the event loop, without saying what changed
- At most one notice per half-second window however many files change
- One notice per started watch, also when nothing changed: it covers what was written before the watch stood
- At most one notice per 10 seconds for writes to agents' session transcripts alone; the last write is told too, unless the last listener leaves first

Invariants:
- The releases folder and symlinks leading outside the two roots must stay unwatched: they hold tens of thousands to millions of folders
- The run-facts folder stays unwatched while no view reads it: the factory records measurements there, and each notice makes open views re-read
- Runner locks must stay noticed: a runner that ends removes its lock, which tells its end; one killed outright leaves the lock file as it was, which causes no notice
- A transcript notice that waits for its interval never delays the notice of another change
- Folders are watched one by one, not recursively, because a recursive watch follows every symlink below it
- A replaced watch is closed only after its successor stands and its pending events were read, else a folder created in between stays unwatched
- Folders that had no watch until a new one stood are scanned again after it stands
- The set later scans are compared with holds only folders the running watch was given: a deleted folder kept in it would never be watched again once re-created
- Listeners are added from the event loop

State:
- One watch thread per process, started with the first listener and stopped after the last
- The next notice's timer and the time until which transcript writes alone cause none

Facts:
- A new kind of runner lock in the factory needs its name added here unless a runner pattern already matches it (<id>.runner.lock is matched in any folder), else its runner's end goes unnoticed
- A new file that factory reads write needs to be silent here, else open pages read in a loop
- A factory read that creates a new folder in the watched set on every run would loop the same way: each started watch notifies once
- Any notice that covers a transcript write seen by the watch restarts the transcripts' 10 seconds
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

- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)
- [`src/lib/factory_client/factory_supervisors.py`](factory_supervisors.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](factory_workspaces.py.md)
- [`src/lib/threads/factory_sessions.py`](../threads/factory_sessions.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factory_home`](#interface-factory_home) | function | ×2 | ×2 | The factory's state folder in Pi's agent folder, resolved on every call. | `src/lib/factory_client/factory_changes.py:113-115` |
| [`FactoryChanges`](#interface-FactoryChanges) | class | ×1 | ×3 | The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop. | `src/lib/factory_client/factory_changes.py:219-352` |
| [`BATCH_MS`](#interface-BATCH_MS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_changes.py:58` |
| [`IDLE_ANSWER_MS`](#interface-IDLE_ANSWER_MS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_changes.py:60` |
| [`RETRY_SECONDS`](#interface-RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_changes.py:56` |
| [`TRANSCRIPT_INTERVAL_SECONDS`](#interface-TRANSCRIPT_INTERVAL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_changes.py:54` |
| [`WINDOW_SECONDS`](#interface-WINDOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_changes.py:53` |
| [`WatchSet`](#interface-WatchSet) | class | ×0 | ×0 | Real paths of the folders to watch. | `src/lib/factory_client/factory_changes.py:87-110` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_changes.py:51` |
| [`scan`](#interface-scan) | function | ×0 | ×0 | The folders to watch now, as real paths; a missing root contributes none. | `src/lib/factory_client/factory_changes.py:186-188` |
| [`scan_below`](#interface-scan_below) | function | ×0 | ×0 | The folders to watch at and below the real paths *starts*, and the memory store's own, which are few. | `src/lib/factory_client/factory_changes.py:176-183` |

<a id="interface-factory_home"></a>

**`factory_home`** · `src/lib/factory_client/factory_changes.py:113-115` · function · ×2 files · ×2 uses

```python
def factory_home() -> Path
```

The factory's state folder in Pi's agent folder, resolved on every call.

<a id="interface-FactoryChanges"></a>

**`FactoryChanges`** · `src/lib/factory_client/factory_changes.py:219-352` · class · ×1 files · ×3 uses

```python
class FactoryChanges
```

The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop.

<a id="interface-BATCH_MS"></a>

**`BATCH_MS`** · `src/lib/factory_client/factory_changes.py:58` · constant · ×0 files · ×0 uses

```python
BATCH_MS
```

<a id="interface-IDLE_ANSWER_MS"></a>

**`IDLE_ANSWER_MS`** · `src/lib/factory_client/factory_changes.py:60` · constant · ×0 files · ×0 uses

```python
IDLE_ANSWER_MS
```

<a id="interface-RETRY_SECONDS"></a>

**`RETRY_SECONDS`** · `src/lib/factory_client/factory_changes.py:56` · constant · ×0 files · ×0 uses

```python
RETRY_SECONDS
```

<a id="interface-TRANSCRIPT_INTERVAL_SECONDS"></a>

**`TRANSCRIPT_INTERVAL_SECONDS`** · `src/lib/factory_client/factory_changes.py:54` · constant · ×0 files · ×0 uses

```python
TRANSCRIPT_INTERVAL_SECONDS
```

<a id="interface-WINDOW_SECONDS"></a>

**`WINDOW_SECONDS`** · `src/lib/factory_client/factory_changes.py:53` · constant · ×0 files · ×0 uses

```python
WINDOW_SECONDS
```

<a id="interface-WatchSet"></a>

**`WatchSet`** · `src/lib/factory_client/factory_changes.py:87-110` · class · ×0 files · ×0 uses

```python
class WatchSet
```

Real paths of the folders to watch.

- `reported`: a change of a file in one of them is a notice
- `structure`: watched only to see a brainstorm log folder appear, their own changes are no notice

<a id="interface-log"></a>

**`log`** · `src/lib/factory_client/factory_changes.py:51` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-scan"></a>

**`scan`** · `src/lib/factory_client/factory_changes.py:186-188` · function · ×0 files · ×0 uses

```python
def scan(factory_root: Path, store_root: Path) -> WatchSet
```

The folders to watch now, as real paths; a missing root contributes none.

<a id="interface-scan_below"></a>

**`scan_below`** · `src/lib/factory_client/factory_changes.py:176-183` · function · ×0 files · ×0 uses

```python
def scan_below(starts: Iterable[str], factory_root: Path, store_root: Path) -> WatchSet
```

The folders to watch at and below the real paths *starts*, and the memory store's own, which are few.
