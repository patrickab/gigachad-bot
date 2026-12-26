# `src/lib/host_files/checkout_watch.py`

Watches git checkouts and reports one when what git says about it changed.

Serves the sidebar's git state: only folders git does not ignore are watched, and a change on disk only makes the watch ask git.

Consumes:
- `git status` and the branch refs of a checkout
- File system events of the watched folders

Provides:
- A report per checkout whose changed files, commit or branches differ from the last look, and one when its watch starts

Facts:
- A further save of an already changed file reports nothing, since git's status stays the same
- Each look is followed by a rest of at least 1 s and ten times what the look took
- A checkout with more than 5000 folders is not watched

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/foundation/git.py`](../foundation/git.py.md)

## Imported by

- [`src/backend/routes/file_watch.py`](../../backend/routes/file_watch.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CheckoutWatcher`](#interface-CheckoutWatcher) | class | ×1 | ×2 | Reports the changed checkouts of one watch set to *on_change*, by the paths the caller gave; `replace` swaps the set. | `src/lib/host_files/checkout_watch.py:201-244` |
| [`DEBOUNCE_MS`](#interface-DEBOUNCE_MS) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:37` |
| [`LONGEST_RETRY_SECONDS`](#interface-LONGEST_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:43` |
| [`MAX_COUNTED_FAILURES`](#interface-MAX_COUNTED_FAILURES) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:44` |
| [`MAX_FOLDERS`](#interface-MAX_FOLDERS) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:46` |
| [`REST_PER_LOOK`](#interface-REST_PER_LOOK) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:40` |
| [`REST_SECONDS`](#interface-REST_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:39` |
| [`RETRY_SECONDS`](#interface-RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:42` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:35` |

<a id="interface-CheckoutWatcher"></a>

**`CheckoutWatcher`** · `src/lib/host_files/checkout_watch.py:201-244` · class · ×1 files · ×2 uses

```python
class CheckoutWatcher
```

Reports the changed checkouts of one watch set to *on_change*, by the paths the caller gave; `replace` swaps the set.

<a id="interface-DEBOUNCE_MS"></a>

**`DEBOUNCE_MS`** · `src/lib/host_files/checkout_watch.py:37` · constant · ×0 files · ×0 uses

```python
DEBOUNCE_MS
```

<a id="interface-LONGEST_RETRY_SECONDS"></a>

**`LONGEST_RETRY_SECONDS`** · `src/lib/host_files/checkout_watch.py:43` · constant · ×0 files · ×0 uses

```python
LONGEST_RETRY_SECONDS
```

<a id="interface-MAX_COUNTED_FAILURES"></a>

**`MAX_COUNTED_FAILURES`** · `src/lib/host_files/checkout_watch.py:44` · constant · ×0 files · ×0 uses

```python
MAX_COUNTED_FAILURES
```

<a id="interface-MAX_FOLDERS"></a>

**`MAX_FOLDERS`** · `src/lib/host_files/checkout_watch.py:46` · constant · ×0 files · ×0 uses

```python
MAX_FOLDERS
```

<a id="interface-REST_PER_LOOK"></a>

**`REST_PER_LOOK`** · `src/lib/host_files/checkout_watch.py:40` · constant · ×0 files · ×0 uses

```python
REST_PER_LOOK
```

<a id="interface-REST_SECONDS"></a>

**`REST_SECONDS`** · `src/lib/host_files/checkout_watch.py:39` · constant · ×0 files · ×0 uses

```python
REST_SECONDS
```

<a id="interface-RETRY_SECONDS"></a>

**`RETRY_SECONDS`** · `src/lib/host_files/checkout_watch.py:42` · constant · ×0 files · ×0 uses

```python
RETRY_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/host_files/checkout_watch.py:35` · constant · ×0 files · ×0 uses

```python
log
```
