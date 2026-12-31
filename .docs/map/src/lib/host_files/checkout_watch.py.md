# `src/lib/host_files/checkout_watch.py`

Watches git checkouts and reports changes of their git state and further saves of changed files.

Serves views that show a checkout's git state or changes: the folders git does not ignore and the repository's git folders are watched, and a change on disk only makes the watch ask git.

Consumes:
- `git status` and the branch refs of a checkout
- File system events of the watched folders
- Modification time and size of the files git lists as changed

Provides:
- A `changed` report per checkout whose changed files, commit or branches differ from the last look, and one when its watch starts
- A `saved` report when that state is the same but a changed file's modification time or size is not
- An `unwatched` report, once and last, for a checkout with more than 5000 folders
- A checkout git cannot answer for, such as a missing folder, is tried again with growing pauses of 1 to 60 s

Facts:
- The folders holding listed files are computed on strings: a `Path` per file holds the interpreter lock long enough to stall the event loop
- One look at git sends at most one of `changed` and `saved`
- git's status paths are relative to the repository's top, which is found by walking up to `.git`, as the watched folder may lie below it
- Each look is followed by a rest of at least 0.3 s and ten times what the look took
- An ignored file reports nothing

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/foundation/git.py`](../foundation/git.py.md)

## Imported by

- [`src/backend/routes/file_watch.py`](../../backend/routes/file_watch.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CheckoutReport`](#interface-CheckoutReport) | class | ×1 | ×1 | What the watch tells of a checkout. | `src/lib/host_files/checkout_watch.py:45-55` |
| [`CheckoutWatcher`](#interface-CheckoutWatcher) | class | ×1 | ×2 | Watches a set of checkouts and tells *on_report* about each by the path the caller gave. | `src/lib/host_files/checkout_watch.py:262-305` |
| [`DEBOUNCE_MS`](#interface-DEBOUNCE_MS) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:31` |
| [`FIELDS_BEFORE_PATH`](#interface-FIELDS_BEFORE_PATH) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:41` |
| [`LONGEST_RETRY_SECONDS`](#interface-LONGEST_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:36` |
| [`MAX_COUNTED_FAILURES`](#interface-MAX_COUNTED_FAILURES) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:37` |
| [`MAX_FOLDERS`](#interface-MAX_FOLDERS) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:39` |
| [`RENAMED_ENTRY`](#interface-RENAMED_ENTRY) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:42` |
| [`REST_PER_LOOK`](#interface-REST_PER_LOOK) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:34` |
| [`REST_SECONDS`](#interface-REST_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:33` |
| [`RETRY_SECONDS`](#interface-RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:35` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_files/checkout_watch.py:29` |

<a id="interface-CheckoutReport"></a>

**`CheckoutReport`** · `src/lib/host_files/checkout_watch.py:45-55` · class · ×1 files · ×1 uses

```python
class CheckoutReport(StrEnum)
```

What the watch tells of a checkout.

- `CHANGED`: git's status, the commit or a branch differs, or the watch just started
- `SAVED`: the git state is the same, but a file that counts as changed was written again
- `UNWATCHED`: more than `MAX_FOLDERS` folders, the last report of this checkout

<a id="interface-CheckoutWatcher"></a>

**`CheckoutWatcher`** · `src/lib/host_files/checkout_watch.py:262-305` · class · ×1 files · ×2 uses

```python
class CheckoutWatcher
```

Watches a set of checkouts and tells *on_report* about each by the path the caller gave.

<a id="interface-DEBOUNCE_MS"></a>

**`DEBOUNCE_MS`** · `src/lib/host_files/checkout_watch.py:31` · constant · ×0 files · ×0 uses

```python
DEBOUNCE_MS
```

<a id="interface-FIELDS_BEFORE_PATH"></a>

**`FIELDS_BEFORE_PATH`** · `src/lib/host_files/checkout_watch.py:41` · constant · ×0 files · ×0 uses

```python
FIELDS_BEFORE_PATH
```

<a id="interface-LONGEST_RETRY_SECONDS"></a>

**`LONGEST_RETRY_SECONDS`** · `src/lib/host_files/checkout_watch.py:36` · constant · ×0 files · ×0 uses

```python
LONGEST_RETRY_SECONDS
```

<a id="interface-MAX_COUNTED_FAILURES"></a>

**`MAX_COUNTED_FAILURES`** · `src/lib/host_files/checkout_watch.py:37` · constant · ×0 files · ×0 uses

```python
MAX_COUNTED_FAILURES
```

<a id="interface-MAX_FOLDERS"></a>

**`MAX_FOLDERS`** · `src/lib/host_files/checkout_watch.py:39` · constant · ×0 files · ×0 uses

```python
MAX_FOLDERS
```

<a id="interface-RENAMED_ENTRY"></a>

**`RENAMED_ENTRY`** · `src/lib/host_files/checkout_watch.py:42` · constant · ×0 files · ×0 uses

```python
RENAMED_ENTRY
```

<a id="interface-REST_PER_LOOK"></a>

**`REST_PER_LOOK`** · `src/lib/host_files/checkout_watch.py:34` · constant · ×0 files · ×0 uses

```python
REST_PER_LOOK
```

<a id="interface-REST_SECONDS"></a>

**`REST_SECONDS`** · `src/lib/host_files/checkout_watch.py:33` · constant · ×0 files · ×0 uses

```python
REST_SECONDS
```

<a id="interface-RETRY_SECONDS"></a>

**`RETRY_SECONDS`** · `src/lib/host_files/checkout_watch.py:35` · constant · ×0 files · ×0 uses

```python
RETRY_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/host_files/checkout_watch.py:29` · constant · ×0 files · ×0 uses

```python
log
```
