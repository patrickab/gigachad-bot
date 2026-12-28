# `src/lib/threads/thread_imports.py`

Serves threads imported from old Pi and OMP session files, and finds terminal sessions to adopt.

Consumes:
- The `imported_threads` table
- The session file reader

Provides:
- Summaries and history of read-only imports
- Which original sessions lists hide

Facts:
- Original files are only read, and again only after their size or time changed; a gone file yields nothing
- A thread list needs only an original's last entry time, read from the file's end; a read-only summary parses the whole file

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/model_access/pi_session_files.py`](../model_access/pi_session_files.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)
- [`src/lib/threads/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)
- [`src/lib/threads/workbench_chats.py`](workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadImports`](#interface-ThreadImports) | class | ×8 | ×13 | The imports of every user; callers check ownership. | `src/lib/threads/thread_imports.py:60-93` |
| [`ImportedThread`](#interface-ImportedThread) | class | ×1 | ×3 | One import. | `src/lib/threads/thread_imports.py:33-57` |
| [`terminal_sessions`](#interface-terminal_sessions) | function | ×1 | ×1 | The session files under *roots* that a user ran in a terminal, newest first. | `src/lib/threads/thread_imports.py:101-104` |
| [`HISTORY_ITEM_PREFIX`](#interface-HISTORY_ITEM_PREFIX) | constant | ×0 | ×0 |  | `src/lib/threads/thread_imports.py:24` |
| [`READ_ONLY_HARNESS`](#interface-READ_ONLY_HARNESS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_imports.py:25` |
| [`UNKNOWN_MODEL`](#interface-UNKNOWN_MODEL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_imports.py:26` |
| [`hidden_original_ids`](#interface-hidden_original_ids) | function | ×0 | ×0 | The import originals among *listed_ids* that lists leave out, since their import shows them. | `src/lib/threads/thread_imports.py:169-174` |
| [`last_entry_time`](#interface-last_entry_time) | function | ×0 | ×0 | The original file's last entry timestamp; None when the file is gone or no entry has one. | `src/lib/threads/thread_imports.py:138-143` |
| [`read_history`](#interface-read_history) | function | ×0 | ×0 | What the engine's transcript lacks of the session, under ids that never meet the engine's; None when the file is gone. | `src/lib/threads/thread_imports.py:190-202` |
| [`read_only_summary`](#interface-read_only_summary) | function | ×0 | ×0 | A read-only import's summary from its original file; None when the file is gone or no session file. | `src/lib/threads/thread_imports.py:146-166` |
| [`with_imported`](#interface-with_imported) | function | ×0 | ×0 | The summary with where its thread was imported from, if it was. | `src/lib/threads/thread_imports.py:107-111` |

<a id="interface-ThreadImports"></a>

**`ThreadImports`** · `src/lib/threads/thread_imports.py:60-93` · class · ×8 files · ×13 uses

```python
class ThreadImports
```

The imports of every user; callers check ownership.

<a id="interface-ImportedThread"></a>

**`ImportedThread`** · `src/lib/threads/thread_imports.py:33-57` · class · ×1 files · ×3 uses

```python
class ImportedThread
```

One import.

Attributes
----------
archived : bool
    Counts for a read-only import; the engine keeps the state of a continuable one.
synced_last_entry : str | None
    Time of the original's last entry that the engine's copy holds, None when not known.

<a id="interface-terminal_sessions"></a>

**`terminal_sessions`** · `src/lib/threads/thread_imports.py:101-104` · function · ×1 files · ×1 uses

```python
def terminal_sessions(roots: Iterable[Path]) -> list[pi_session_files.SessionListing]
```

The session files under *roots* that a user ran in a terminal, newest first.

<a id="interface-HISTORY_ITEM_PREFIX"></a>

**`HISTORY_ITEM_PREFIX`** · `src/lib/threads/thread_imports.py:24` · constant · ×0 files · ×0 uses

```python
HISTORY_ITEM_PREFIX
```

<a id="interface-READ_ONLY_HARNESS"></a>

**`READ_ONLY_HARNESS`** · `src/lib/threads/thread_imports.py:25` · constant · ×0 files · ×0 uses

```python
READ_ONLY_HARNESS
```

<a id="interface-UNKNOWN_MODEL"></a>

**`UNKNOWN_MODEL`** · `src/lib/threads/thread_imports.py:26` · constant · ×0 files · ×0 uses

```python
UNKNOWN_MODEL
```

<a id="interface-hidden_original_ids"></a>

**`hidden_original_ids`** · `src/lib/threads/thread_imports.py:169-174` · function · ×0 files · ×0 uses

```python
def hidden_original_ids(imports: ThreadImports, listed_ids: Iterable[str]) -> set[str]
```

The import originals among *listed_ids* that lists leave out, since their import shows them.

The original of a continuable import stays listed when its file is gone or was continued in a terminal since the import.

<a id="interface-last_entry_time"></a>

**`last_entry_time`** · `src/lib/threads/thread_imports.py:138-143` · function · ×0 files · ×0 uses

```python
def last_entry_time(path: Path) -> str | None
```

The original file's last entry timestamp; None when the file is gone or no entry has one.

<a id="interface-read_history"></a>

**`read_history`** · `src/lib/threads/thread_imports.py:190-202` · function · ×0 files · ×0 uses

```python
def read_history(imported: ImportedThread) -> SessionTranscript | None
```

What the engine's transcript lacks of the session, under ids that never meet the engine's; None when the file is gone.

That is the whole session of a read-only import and nothing of a continuable one.

<a id="interface-read_only_summary"></a>

**`read_only_summary`** · `src/lib/threads/thread_imports.py:146-166` · function · ×0 files · ×0 uses

```python
def read_only_summary(imported: ImportedThread) -> engine.ThreadSummary | None
```

A read-only import's summary from its original file; None when the file is gone or no session file.

<a id="interface-with_imported"></a>

**`with_imported`** · `src/lib/threads/thread_imports.py:107-111` · function · ×0 files · ×0 uses

```python
def with_imported(summary: engine.ThreadSummary, imported: ImportedThread | None) -> engine.ThreadSummary
```

The summary with where its thread was imported from, if it was.
