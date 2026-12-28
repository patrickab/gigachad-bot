# `src/lib/host_files/file_watch.py`

Reports changed files live from a set of watched files and folders that the caller can swap at any time.

Lets open views and plugin pages notice edits made on disk. Each watched folder runs in a thread of its own, so changing the set does not restart the watches that stay.

Consumes:
- The watchfiles library for file system events
- The LaTeX build-output test, to leave build files out of folder watches

Provides:
- One callback per changed path on the event loop, with the path as the caller registered it
- Each path that is new in a watch is reported once that watch runs, changed or not
- A wait until every folder of the current set is watched or its watch has failed

Invariants:
- A path belongs to exactly one folder watch
- A watch thread is never taken from the event loop's executor or anyio's shared pool

State:
- One thread per watched folder and one delivery task per watcher

Facts:
- A file is watched through its parent folder, so a save by temp file and rename is seen
- Folder watches skip .git, node_modules, LaTeX build output and editor scratch files; a file watched by itself is still reported
- A watch ends when its folder is deleted; the next replace starts a new one
- A folder that cannot be read is left out: its readable neighbours are walked one by one

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/host_files/latex.py`](latex.py.md)

## Imported by

- [`src/backend/routes/file_watch.py`](../../backend/routes/file_watch.py.md)
- [`src/lib/host_programs/plugins.py`](../host_programs/plugins.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileWatcher`](#interface-FileWatcher) | class | ×2 | ×5 | Tells *on_change* the changed paths of one watch set, spelled as the caller gave them. | `src/lib/host_files/file_watch.py:122-206` |
| [`DEBOUNCE_MS`](#interface-DEBOUNCE_MS) | constant | ×0 | ×0 |  | `src/lib/host_files/file_watch.py:31` |
| [`QUIET_BATCH_MS`](#interface-QUIET_BATCH_MS) | constant | ×0 | ×0 |  | `src/lib/host_files/file_watch.py:33` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_files/file_watch.py:29` |

<a id="interface-FileWatcher"></a>

**`FileWatcher`** · `src/lib/host_files/file_watch.py:122-206` · class · ×2 files · ×5 uses

```python
class FileWatcher
```

Tells *on_change* the changed paths of one watch set, spelled as the caller gave them.

<a id="interface-DEBOUNCE_MS"></a>

**`DEBOUNCE_MS`** · `src/lib/host_files/file_watch.py:31` · constant · ×0 files · ×0 uses

```python
DEBOUNCE_MS
```

<a id="interface-QUIET_BATCH_MS"></a>

**`QUIET_BATCH_MS`** · `src/lib/host_files/file_watch.py:33` · constant · ×0 files · ×0 uses

```python
QUIET_BATCH_MS
```

<a id="interface-log"></a>

**`log`** · `src/lib/host_files/file_watch.py:29` · constant · ×0 files · ×0 uses

```python
log
```
