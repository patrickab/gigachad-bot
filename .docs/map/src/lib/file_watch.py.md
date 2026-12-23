# `src/lib/file_watch.py`

Live reports of changed files: a replaceable set of files and folders watched with `watchfiles`.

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
| [`FileWatcher`](#interface-FileWatcher) | class | ×2 | ×4 | Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole. | `src/lib/file_watch.py:53-120` |
| [`DEBOUNCE_MS`](#interface-DEBOUNCE_MS) | constant | ×0 | ×0 |  | `src/lib/file_watch.py:27` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/file_watch.py:25` |

<a id="interface-FileWatcher"></a>

**`FileWatcher`** · `src/lib/file_watch.py:53-120` · class · ×2 files · ×4 uses

```python
class FileWatcher
```

Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole.

Every watch blocks a thread of its own, started here and never taken from the event loop's executor or anyio's shared
pool, which sync routes depend on. A watch ends within a polling step of its set being replaced or closed.

<a id="interface-DEBOUNCE_MS"></a>

**`DEBOUNCE_MS`** · `src/lib/file_watch.py:27` · constant · ×0 files · ×0 uses

```python
DEBOUNCE_MS
```

<a id="interface-log"></a>

**`log`** · `src/lib/file_watch.py:25` · constant · ×0 files · ×0 uses

```python
log
```
