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
| [`ThreadImports`](#interface-ThreadImports) | class | ×8 | ×13 | The `imported_threads` record of every user; ownership stays with `lib.threads.thread_owners`. | `src/lib/threads/thread_imports.py:68-106` |
| [`ImportedThread`](#interface-ImportedThread) | class | ×1 | ×3 | One import; `archived` is the read-only thread's own state (continuable threads archive in the engine). | `src/lib/threads/thread_imports.py:46-65` |
| [`terminal_sessions`](#interface-terminal_sessions) | function | ×1 | ×1 | The session files under *roots* a user ran in a terminal, newest first: never the engine's own files. | `src/lib/threads/thread_imports.py:114-117` |
| [`HISTORY_ITEM_PREFIX`](#interface-HISTORY_ITEM_PREFIX) | constant | ×0 | ×0 |  | `src/lib/threads/thread_imports.py:36` |
| [`READ_ONLY_HARNESS`](#interface-READ_ONLY_HARNESS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_imports.py:37` |
| [`UNKNOWN_MODEL`](#interface-UNKNOWN_MODEL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_imports.py:39` |
| [`hidden_original_ids`](#interface-hidden_original_ids) | function | ×0 | ×0 | The import originals among *listed_ids* that lists leave out: their import shows them. | `src/lib/threads/thread_imports.py:183-189` |
| [`last_entry_time`](#interface-last_entry_time) | function | ×0 | ×0 | The original file's last entry timestamp; None when the file is gone or no entry has one. | `src/lib/threads/thread_imports.py:152-157` |
| [`read_history`](#interface-read_history) | function | ×0 | ×0 | A read-only import's file items, ids prefixed so they never meet engine ids; None when the file is gone. | `src/lib/threads/thread_imports.py:205-217` |
| [`read_only_summary`](#interface-read_only_summary) | function | ×0 | ×0 | A read-only import's summary from its original file; None when the file is gone or no session file. | `src/lib/threads/thread_imports.py:160-180` |
| [`with_imported`](#interface-with_imported) | function | ×0 | ×0 | The summary carrying where its thread was imported from, unchanged for a thread that was not imported. | `src/lib/threads/thread_imports.py:120-124` |

<a id="interface-ThreadImports"></a>

**`ThreadImports`** · `src/lib/threads/thread_imports.py:68-106` · class · ×8 files · ×13 uses

```python
class ThreadImports
```

The `imported_threads` record of every user; ownership stays with `lib.threads.thread_owners`.

<a id="interface-ImportedThread"></a>

**`ImportedThread`** · `src/lib/threads/thread_imports.py:46-65` · class · ×1 files · ×3 uses

```python
class ImportedThread
```

One import; `archived` is the read-only thread's own state (continuable threads archive in the engine).

`synced_last_entry` is the original file's last entry time the engine copy holds; None when not known.

<a id="interface-terminal_sessions"></a>

**`terminal_sessions`** · `src/lib/threads/thread_imports.py:114-117` · function · ×1 files · ×1 uses

```python
def terminal_sessions(roots: Iterable[Path]) -> list[pi_session_files.SessionListing]
```

The session files under *roots* a user ran in a terminal, newest first: never the engine's own files.

<a id="interface-HISTORY_ITEM_PREFIX"></a>

**`HISTORY_ITEM_PREFIX`** · `src/lib/threads/thread_imports.py:36` · constant · ×0 files · ×0 uses

```python
HISTORY_ITEM_PREFIX
```

<a id="interface-READ_ONLY_HARNESS"></a>

**`READ_ONLY_HARNESS`** · `src/lib/threads/thread_imports.py:37` · constant · ×0 files · ×0 uses

```python
READ_ONLY_HARNESS
```

<a id="interface-UNKNOWN_MODEL"></a>

**`UNKNOWN_MODEL`** · `src/lib/threads/thread_imports.py:39` · constant · ×0 files · ×0 uses

```python
UNKNOWN_MODEL
```

<a id="interface-hidden_original_ids"></a>

**`hidden_original_ids`** · `src/lib/threads/thread_imports.py:183-189` · function · ×0 files · ×0 uses

```python
def hidden_original_ids(imports: ThreadImports, listed_ids: Iterable[str]) -> set[str]
```

The import originals among *listed_ids* that lists leave out: their import shows them.

Kept listed: a continuable import's original that is gone or got entries after the import's last sync (continued
in a terminal). An import whose last sync is not known counts as synced.

<a id="interface-last_entry_time"></a>

**`last_entry_time`** · `src/lib/threads/thread_imports.py:152-157` · function · ×0 files · ×0 uses

```python
def last_entry_time(path: Path) -> str | None
```

The original file's last entry timestamp; None when the file is gone or no entry has one.

<a id="interface-read_history"></a>

**`read_history`** · `src/lib/threads/thread_imports.py:205-217` · function · ×0 files · ×0 uses

```python
def read_history(imported: ImportedThread) -> SessionTranscript | None
```

A read-only import's file items, ids prefixed so they never meet engine ids; None when the file is gone.

A continuable import has none: its engine transcript holds the whole session.

<a id="interface-read_only_summary"></a>

**`read_only_summary`** · `src/lib/threads/thread_imports.py:160-180` · function · ×0 files · ×0 uses

```python
def read_only_summary(imported: ImportedThread) -> engine.ThreadSummary | None
```

A read-only import's summary from its original file; None when the file is gone or no session file.

<a id="interface-with_imported"></a>

**`with_imported`** · `src/lib/threads/thread_imports.py:120-124` · function · ×0 files · ×0 uses

```python
def with_imported(summary: engine.ThreadSummary, imported: ImportedThread | None) -> engine.ThreadSummary
```

The summary carrying where its thread was imported from, unchanged for a thread that was not imported.
