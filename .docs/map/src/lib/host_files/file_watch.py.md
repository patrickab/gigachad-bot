# `src/lib/host_files/file_watch.py`

Live reports of changed files: a replaceable set of files and folders watched with `watchfiles`.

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
| [`FileWatcher`](#interface-FileWatcher) | class | ×2 | ×4 | Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole. | `src/lib/host_files/file_watch.py:131-213` |
| [`DEBOUNCE_MS`](#interface-DEBOUNCE_MS) | constant | ×0 | ×0 |  | `src/lib/host_files/file_watch.py:37` |
| [`QUIET_BATCH_MS`](#interface-QUIET_BATCH_MS) | constant | ×0 | ×0 |  | `src/lib/host_files/file_watch.py:39` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_files/file_watch.py:35` |

<a id="interface-FileWatcher"></a>

**`FileWatcher`** · `src/lib/host_files/file_watch.py:131-213` · class · ×2 files · ×4 uses

```python
class FileWatcher
```

Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole.

Every watch blocks a thread of its own, started here and never taken from the event loop's executor or anyio's shared
pool, which sync routes depend on. A watch ends within a polling step of its folder leaving the set or `close`.

<a id="interface-DEBOUNCE_MS"></a>

**`DEBOUNCE_MS`** · `src/lib/host_files/file_watch.py:37` · constant · ×0 files · ×0 uses

```python
DEBOUNCE_MS
```

<a id="interface-QUIET_BATCH_MS"></a>

**`QUIET_BATCH_MS`** · `src/lib/host_files/file_watch.py:39` · constant · ×0 files · ×0 uses

```python
QUIET_BATCH_MS
```

<a id="interface-log"></a>

**`log`** · `src/lib/host_files/file_watch.py:35` · constant · ×0 files · ×0 uses

```python
log
```
