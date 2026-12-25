# `src/lib/file_watch.py`

Watches a changeable set of files and folders on disk and reports each changed path live.

Lets the app notice edits made outside it. The caller hands over a set of files and folders and an async callback, and may swap the set at any time: folders that stay in it are watched on without a break.

Consumes:
- File system change batches from `watchfiles`
- A running event loop, required when the watcher is created
- The LaTeX build output rule, to leave out compiler files below watched folders

Provides:
- One callback per changed path and 100 ms debounce window, for created, modified, moved-in and deleted files
- One callback for every path that joins a watch, changed or not, a folder by its own path: a path new in the set, and one another watch takes over because the folders around it changed
- A close that waits until every watch thread has ended

Invariants:
- The callback for a path that joins a watch comes only once that watch runs, so a reader told of it misses no write before it
- A folder that stays in the set keeps its running watch, unless it is now inside another followed folder or its watch has ended
- A path that left the set is no longer reported, even when its report was already queued, except where a followed folder still holds it
- A followed path is reported by exactly one watch: that of the outermost followed folder around it, or that of its parent folder when there is none or the folder's watch skips it

State:
- Per watcher: the running watch of each folder with the followed paths it reports for, the queue of reports and the threads that have not ended

Facts:
- Starting a watch walks the folder's whole tree while holding the GIL, which stalls the event loop for large folders: do not restart watches needlessly
- The recursive walk of `watchfiles` ends at the first unreadable folder, also with `ignore_permission_denied`, which then silently leaves the remaining siblings unwatched; the subfolders around unreadable ones are therefore named as watch paths too
- A watch ends when its own folder is deleted or moved; the next set change starts it again. When a folder above it is moved away and recreated, nobody notices and the watch stays on the moved folder
- `followed` is set before `is_running` is read and the watch thread does it in the opposite order; swapping either loses the report of a path added while the watch starts
- A stopped watch drops its unfinished debounce batch, which the report on joining the next watch makes up for
- Changes are filtered after `watch` yields them: its own filter holds back batches without accepted changes, which would delay the first reports in a busy folder
- A single file is watched through its parent folder: editors save by renaming a temp file over it, which a watch on the file would miss
- Each watch blocks its own daemon thread, so it never uses up the shared thread pool that sync routes need
- A build output file is reported only when it is watched explicitly
- A watch that fails with an OS error is only logged and reports nothing until the next set change starts it again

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
| [`FileWatcher`](#interface-FileWatcher) | class | ×2 | ×4 | Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole. | `src/lib/file_watch.py:131-213` |
| [`DEBOUNCE_MS`](#interface-DEBOUNCE_MS) | constant | ×0 | ×0 |  | `src/lib/file_watch.py:37` |
| [`QUIET_BATCH_MS`](#interface-QUIET_BATCH_MS) | constant | ×0 | ×0 |  | `src/lib/file_watch.py:39` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/file_watch.py:35` |

<a id="interface-FileWatcher"></a>

**`FileWatcher`** · `src/lib/file_watch.py:131-213` · class · ×2 files · ×4 uses

```python
class FileWatcher
```

Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole.

Every watch blocks a thread of its own, started here and never taken from the event loop's executor or anyio's shared
pool, which sync routes depend on. A watch ends within a polling step of its folder leaving the set or `close`.

<a id="interface-DEBOUNCE_MS"></a>

**`DEBOUNCE_MS`** · `src/lib/file_watch.py:37` · constant · ×0 files · ×0 uses

```python
DEBOUNCE_MS
```

<a id="interface-QUIET_BATCH_MS"></a>

**`QUIET_BATCH_MS`** · `src/lib/file_watch.py:39` · constant · ×0 files · ×0 uses

```python
QUIET_BATCH_MS
```

<a id="interface-log"></a>

**`log`** · `src/lib/file_watch.py:35` · constant · ×0 files · ×0 uses

```python
log
```
