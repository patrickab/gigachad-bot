# `src/lib/thread_imports.py`

Serves agent threads that were once imported from old Pi and OMP session files on disk.

Some threads were made from session files that Pi or OMP (two coding-agent harnesses) had written earlier. A continuable import lives on in the agent engine; a read-only one, whose file the engine refused, exists only as a database record and its original file, so its summary and history are built here. No new imports are recorded any more. The module also finds the sessions a user ran in a terminal, which are candidates for adoption as threads.

Consumes:
- Table `imported_threads`: one record per import, with the original file's path and whether the engine can continue it
- The original session files, only ever read, through the session file parser `lib.pi_session_files`

Provides:
- A notification to every worker, through `lib.thread_owners`, when a read-only import's archived state is written
- Summary and transcript of a read-only import, for the thread routes
- Which of the listed session ids thread lists leave out because their import already shows them
- The session files under given roots that lie where terminal sessions do; copies of imports and files flat in a root are left out, but threads the Pi engine created are among them, which the caller must filter out

Invariants:
- History item ids carry the `history:` prefix so they never collide with engine item ids
- The `archived` column counts only for read-only imports; a continuable thread is archived in the engine
- A missing original file yields None, never an error
- Every recorded path ends in `_<session id>.jsonl` and the id holds no underscore: the database finds an original's imports by that ending

State:
- Per process, two caches keyed by path, size and mtime: the last entry time of a continuable import's original, and header and session facts of a read-only one

Facts:
- Thread lists and search open only originals that are themselves among the user's listed threads, and the files of listed read-only imports; the other imports cost no file access
- A listed original whose import has a known sync time is read from its end only, once per process and after each change; parsing it whole made the first list after a restart take seconds
- A read-only import's summary parses the whole file, since name and model can stand anywhere in it
- The ending is matched with `split_part` and a join on `unnest`: a regular expression over all paths or `= ANY` on a long id list costs tens to hundreds of milliseconds
- `read_history` answers a continuable import with an empty, complete transcript on purpose: the engine's transcript already holds the whole session
- An original that got entries after a continuable import's last sync stays listed beside its import; an import with no known sync time counts as synced and hides its original
- When the original file is gone, a read-only import still hides that session id, a continuable one does not

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/pi_session_files.py`](pi_session_files.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/backend/thread_feed.py`](../backend/thread_feed.py.md)
- [`src/lib/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/user_threads.py`](user_threads.py.md)
- [`src/lib/workbench/chats.py`](workbench/chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadImports`](#interface-ThreadImports) | class | ×7 | ×12 | The `imported_threads` record of every user; ownership stays with `lib.thread_owners`. | `src/lib/thread_imports.py:66-104` |
| [`ImportedThread`](#interface-ImportedThread) | class | ×1 | ×3 | One import; `archived` is the read-only thread's own state (continuable threads archive in the engine). | `src/lib/thread_imports.py:44-63` |
| [`terminal_sessions`](#interface-terminal_sessions) | function | ×1 | ×1 | The session files under *roots* a user ran in a terminal, newest first: never the engine's own files. | `src/lib/thread_imports.py:112-115` |
| [`HISTORY_ITEM_PREFIX`](#interface-HISTORY_ITEM_PREFIX) | constant | ×0 | ×0 |  | `src/lib/thread_imports.py:34` |
| [`READ_ONLY_HARNESS`](#interface-READ_ONLY_HARNESS) | constant | ×0 | ×0 |  | `src/lib/thread_imports.py:35` |
| [`UNKNOWN_MODEL`](#interface-UNKNOWN_MODEL) | constant | ×0 | ×0 |  | `src/lib/thread_imports.py:37` |
| [`hidden_original_ids`](#interface-hidden_original_ids) | function | ×0 | ×0 | The import originals among *listed_ids* that lists leave out: their import shows them. | `src/lib/thread_imports.py:181-187` |
| [`last_entry_time`](#interface-last_entry_time) | function | ×0 | ×0 | The original file's last entry timestamp; None when the file is gone or no entry has one. | `src/lib/thread_imports.py:150-155` |
| [`read_history`](#interface-read_history) | function | ×0 | ×0 | A read-only import's file items, ids prefixed so they never meet engine ids; None when the file is gone. | `src/lib/thread_imports.py:203-215` |
| [`read_only_summary`](#interface-read_only_summary) | function | ×0 | ×0 | A read-only import's summary from its original file; None when the file is gone or no session file. | `src/lib/thread_imports.py:158-178` |
| [`with_imported`](#interface-with_imported) | function | ×0 | ×0 | The summary carrying where its thread was imported from, unchanged for a thread that was not imported. | `src/lib/thread_imports.py:118-122` |

<a id="interface-ThreadImports"></a>

**`ThreadImports`** · `src/lib/thread_imports.py:66-104` · class · ×7 files · ×12 uses

```python
class ThreadImports
```

The `imported_threads` record of every user; ownership stays with `lib.thread_owners`.

<a id="interface-ImportedThread"></a>

**`ImportedThread`** · `src/lib/thread_imports.py:44-63` · class · ×1 files · ×3 uses

```python
class ImportedThread
```

One import; `archived` is the read-only thread's own state (continuable threads archive in the engine).

`synced_last_entry` is the original file's last entry time the engine copy holds; None when not known.

<a id="interface-terminal_sessions"></a>

**`terminal_sessions`** · `src/lib/thread_imports.py:112-115` · function · ×1 files · ×1 uses

```python
def terminal_sessions(roots: Iterable[Path]) -> list[pi_session_files.SessionListing]
```

The session files under *roots* a user ran in a terminal, newest first: never the engine's own files.

<a id="interface-HISTORY_ITEM_PREFIX"></a>

**`HISTORY_ITEM_PREFIX`** · `src/lib/thread_imports.py:34` · constant · ×0 files · ×0 uses

```python
HISTORY_ITEM_PREFIX
```

<a id="interface-READ_ONLY_HARNESS"></a>

**`READ_ONLY_HARNESS`** · `src/lib/thread_imports.py:35` · constant · ×0 files · ×0 uses

```python
READ_ONLY_HARNESS
```

<a id="interface-UNKNOWN_MODEL"></a>

**`UNKNOWN_MODEL`** · `src/lib/thread_imports.py:37` · constant · ×0 files · ×0 uses

```python
UNKNOWN_MODEL
```

<a id="interface-hidden_original_ids"></a>

**`hidden_original_ids`** · `src/lib/thread_imports.py:181-187` · function · ×0 files · ×0 uses

```python
def hidden_original_ids(imports: ThreadImports, listed_ids: Iterable[str]) -> set[str]
```

The import originals among *listed_ids* that lists leave out: their import shows them.

Kept listed: a continuable import's original that is gone or got entries after the import's last sync (continued
in a terminal). An import whose last sync is not known counts as synced.

<a id="interface-last_entry_time"></a>

**`last_entry_time`** · `src/lib/thread_imports.py:150-155` · function · ×0 files · ×0 uses

```python
def last_entry_time(path: Path) -> str | None
```

The original file's last entry timestamp; None when the file is gone or no entry has one.

<a id="interface-read_history"></a>

**`read_history`** · `src/lib/thread_imports.py:203-215` · function · ×0 files · ×0 uses

```python
def read_history(imported: ImportedThread) -> SessionTranscript | None
```

A read-only import's file items, ids prefixed so they never meet engine ids; None when the file is gone.

A continuable import has none: its engine transcript holds the whole session.

<a id="interface-read_only_summary"></a>

**`read_only_summary`** · `src/lib/thread_imports.py:158-178` · function · ×0 files · ×0 uses

```python
def read_only_summary(imported: ImportedThread) -> engine.ThreadSummary | None
```

A read-only import's summary from its original file; None when the file is gone or no session file.

<a id="interface-with_imported"></a>

**`with_imported`** · `src/lib/thread_imports.py:118-122` · function · ×0 files · ×0 uses

```python
def with_imported(summary: engine.ThreadSummary, imported: ImportedThread | None) -> engine.ThreadSummary
```

The summary carrying where its thread was imported from, unchanged for a thread that was not imported.
