# `src/lib/file_watch.py`

Watches a changeable set of files and folders on disk and reports each changed path live.

Lets the app notice edits made outside it. The caller hands over a set of files and folders and an async callback; swapping the set ends the old watches and starts new ones.

Consumes:
- File system change batches from `watchfiles`
- A running event loop, required when the watcher is created
- The LaTeX build output rule, to leave out compiler files below watched folders

Provides:
- One callback per changed path and 100 ms debounce window, for created, modified, moved-in and deleted files
- After the set is replaced, one callback per file and folder that was in the previous set too, changed or not, a folder by its own path
- A close that waits until every watch thread has ended

Invariants:
- After the set is replaced, changes seen by the old set are no longer reported, even when already queued
- A path that stays in the set is reported only once its new watch runs, so a reader told of it misses no write between the two watches
- A changed file below a watched folder is reported by the folder's watch, or by its own when it is watched explicitly and the folder's watch skips it, never by both

State:
- Per watcher: the current stop signal, the paths of the current set, the queue of reports and the threads that have not ended

Facts:
- A stopped watch drops its unfinished debounce batch, so starting the new watch before stopping the old one would still lose writes
- Changes are filtered after `watch` yields them: its own filter holds back batches without accepted changes, which would delay the report of the kept paths in a busy folder
- A quiet watch yields an empty batch every 100 ms; the first batch, empty or not, shows that the watch runs
- A single file is watched through its parent folder: editors save by renaming a temp file over it, which a watch on the file would miss
- Each watch blocks its own daemon thread, so it never uses up the shared thread pool that sync routes need
- A build output file is reported only when it is watched explicitly
- Editor scratch files such as `.swp`, `~` and Neovim's `4913` are left out below folders
- A watch that fails with an OS error is only logged and reports nothing more, the kept paths included when it fails at its start

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/latex.py`](latex.py.md)

## Imported by

- [`src/backend/routes/file_watch.py`](../backend/routes/file_watch.py.md)
- [`src/lib/plugins.py`](plugins.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileWatcher`](#interface-FileWatcher) | class | ×2 | ×4 | Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole. | `src/lib/file_watch.py:56-158` |
| [`DEBOUNCE_MS`](#interface-DEBOUNCE_MS) | constant | ×0 | ×0 |  | `src/lib/file_watch.py:28` |
| [`QUIET_BATCH_MS`](#interface-QUIET_BATCH_MS) | constant | ×0 | ×0 |  | `src/lib/file_watch.py:30` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/file_watch.py:26` |

<a id="interface-FileWatcher"></a>

**`FileWatcher`** · `src/lib/file_watch.py:56-158` · class · ×2 files · ×4 uses

```python
class FileWatcher
```

Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole.

Every watch blocks a thread of its own, started here and never taken from the event loop's executor or anyio's shared
pool, which sync routes depend on. A watch ends within a polling step of its set being replaced or closed.

<a id="interface-DEBOUNCE_MS"></a>

**`DEBOUNCE_MS`** · `src/lib/file_watch.py:28` · constant · ×0 files · ×0 uses

```python
DEBOUNCE_MS
```

<a id="interface-QUIET_BATCH_MS"></a>

**`QUIET_BATCH_MS`** · `src/lib/file_watch.py:30` · constant · ×0 files · ×0 uses

```python
QUIET_BATCH_MS
```

<a id="interface-log"></a>

**`log`** · `src/lib/file_watch.py:26` · constant · ×0 files · ×0 uses

```python
log
```
