# `src/lib/thread_imports.py`

Threads made from old Pi and OMP session files: the `imported_threads` record and what gigachad serves from it.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/async_utils.py`](async_utils.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/pi_session_files.py`](pi_session_files.py.md)
- [`src/lib/thread_configs.py`](thread_configs.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/factory_sessions.py`](factory_sessions.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadImports`](#interface-ThreadImports) | class | ×5 | ×14 | The `imported_threads` record of every user; ownership stays with `lib.thread_owners`. | `src/lib/thread_imports.py:94-158` |
| [`ImportedThread`](#interface-ImportedThread) | class | ×2 | ×5 | One import; `archived` is the read-only thread's own state (continuable threads archive in the engine). | `src/lib/thread_imports.py:64-91` |
| [`import_session_file`](#interface-import_session_file) | function | ×1 | ×2 | The import of the session file, made now when it has none; its thread is registered to the user first. | `src/lib/thread_imports.py:187-201` |
| [`importable_sessions`](#interface-importable_sessions) | function | ×1 | ×1 | The session files under *roots* that are no thread yet, newest first: a session shows as its file or its thread. | `src/lib/thread_imports.py:166-184` |
| [`last_entry_time`](#interface-last_entry_time) | function | ×1 | ×2 | The original file's last entry timestamp; None when the file is gone or no entry has one. | `src/lib/thread_imports.py:328-338` |
| [`resync_engine_copy`](#interface-resync_engine_copy) | function | ×1 | ×1 | Append the original file's new entries to the continuable import's engine copy; the number appended. | `src/lib/thread_imports.py:260-277` |
| [`DuplicateImport`](#interface-DuplicateImport) | class | ×0 | ×0 | The file or the thread is already recorded as an import. | `src/lib/thread_imports.py:59-60` |
| [`HISTORY_ITEM_PREFIX`](#interface-HISTORY_ITEM_PREFIX) | constant | ×0 | ×0 |  | `src/lib/thread_imports.py:49` |
| [`READ_ONLY_HARNESS`](#interface-READ_ONLY_HARNESS) | constant | ×0 | ×0 |  | `src/lib/thread_imports.py:53` |
| [`READ_ONLY_ID_PREFIX`](#interface-READ_ONLY_ID_PREFIX) | constant | ×0 | ×0 |  | `src/lib/thread_imports.py:50` |
| [`UNKNOWN_MODEL`](#interface-UNKNOWN_MODEL) | constant | ×0 | ×0 |  | `src/lib/thread_imports.py:55` |
| [`omp_translation_directory`](#interface-omp_translation_directory) | function | ×0 | ×0 |  | `src/lib/thread_imports.py:296-298` |
| [`read_history`](#interface-read_history) | function | ×0 | ×0 | The original file's items, ids prefixed so they never meet engine ids; None when the file is gone. | `src/lib/thread_imports.py:375-382` |
| [`read_only_summary`](#interface-read_only_summary) | function | ×0 | ×0 | A read-only import's summary from its original file; None when the file is gone or no session file. | `src/lib/thread_imports.py:354-372` |
| [`with_imported`](#interface-with_imported) | function | ×0 | ×0 | The summary carrying where its thread was imported from, unchanged for a thread that was not imported. | `src/lib/thread_imports.py:310-321` |
| [`without_projected_history`](#interface-without_projected_history) | function | ×0 | ×0 | The engine items after the projected copy of the old history; all of them when no end is recorded or found. | `src/lib/thread_imports.py:385-391` |

<a id="interface-ThreadImports"></a>

**`ThreadImports`** · `src/lib/thread_imports.py:94-158` · class · ×5 files · ×14 uses

```python
class ThreadImports
```

The `imported_threads` record of every user; ownership stays with `lib.thread_owners`.

`configs` writes an imported thread's config record.

<a id="interface-ImportedThread"></a>

**`ImportedThread`** · `src/lib/thread_imports.py:64-91` · class · ×2 files · ×5 uses

```python
class ImportedThread
```

One import; `archived` is the read-only thread's own state (continuable threads archive in the engine).

`synced_last_entry` is the original file's last entry time the engine copy holds; None when not known.

<a id="interface-import_session_file"></a>

**`import_session_file`** · `src/lib/thread_imports.py:187-201` · function · ×1 files · ×2 uses

```python
async def import_session_file(
    session_file: Path, owners: ThreadOwners, imports: ThreadImports, *, is_read_only_when_refused: bool
) -> ImportedThread
```

The import of the session file, made now when it has none; its thread is registered to the user first.

- The engine refusing the file: with `is_read_only_when_refused` it becomes the read-only `pi-import:<sessionId>`
  thread, else `EngineRejected` escapes and nothing is recorded; `CapabilityUnsupported` always escapes
- Raises `ThreadNotOwned` when another user's thread holds the file

<a id="interface-importable_sessions"></a>

**`importable_sessions`** · `src/lib/thread_imports.py:166-184` · function · ×1 files · ×1 uses

```python
def importable_sessions(
    roots: Iterable[Path], imports: ThreadImports, owners: ThreadOwners
) -> list[pi_session_files.SessionListing]
```

The session files under *roots* that are no thread yet, newest first: a session shows as its file or its thread.

Left out: files an import records (their thread shows), files whose id is a thread's, and the engine's own files
(`pi_session_files.is_engine_file`). An engine file outlives its thread and may belong to another backend's user,
so neither the import record nor the owner list catches every one; importing one would copy a thread.

<a id="interface-last_entry_time"></a>

**`last_entry_time`** · `src/lib/thread_imports.py:328-338` · function · ×1 files · ×2 uses

```python
def last_entry_time(path: Path) -> str | None
```

The original file's last entry timestamp; None when the file is gone or no entry has one.

<a id="interface-resync_engine_copy"></a>

**`resync_engine_copy`** · `src/lib/thread_imports.py:260-277` · function · ×1 files · ×1 uses

```python
async def resync_engine_copy(imported: ImportedThread, imports: ThreadImports) -> int
```

Append the original file's new entries to the continuable import's engine copy; the number appended.

- Success records the file's last entry time as synced and, when entries were appended, the engine's last item as
  the history end
- A `conflict` refusal (running, or continued in the app) records only the last entry time, then escapes

<a id="interface-DuplicateImport"></a>

**`DuplicateImport`** · `src/lib/thread_imports.py:59-60` · class · ×0 files · ×0 uses

```python
class DuplicateImport(ValueError)
```

The file or the thread is already recorded as an import.

<a id="interface-HISTORY_ITEM_PREFIX"></a>

**`HISTORY_ITEM_PREFIX`** · `src/lib/thread_imports.py:49` · constant · ×0 files · ×0 uses

```python
HISTORY_ITEM_PREFIX
```

<a id="interface-READ_ONLY_HARNESS"></a>

**`READ_ONLY_HARNESS`** · `src/lib/thread_imports.py:53` · constant · ×0 files · ×0 uses

```python
READ_ONLY_HARNESS
```

<a id="interface-READ_ONLY_ID_PREFIX"></a>

**`READ_ONLY_ID_PREFIX`** · `src/lib/thread_imports.py:50` · constant · ×0 files · ×0 uses

```python
READ_ONLY_ID_PREFIX
```

<a id="interface-UNKNOWN_MODEL"></a>

**`UNKNOWN_MODEL`** · `src/lib/thread_imports.py:55` · constant · ×0 files · ×0 uses

```python
UNKNOWN_MODEL
```

<a id="interface-omp_translation_directory"></a>

**`omp_translation_directory`** · `src/lib/thread_imports.py:296-298` · function · ×0 files · ×0 uses

```python
def omp_translation_directory() -> Path
```

<a id="interface-read_history"></a>

**`read_history`** · `src/lib/thread_imports.py:375-382` · function · ×0 files · ×0 uses

```python
def read_history(imported: ImportedThread) -> SessionTranscript | None
```

The original file's items, ids prefixed so they never meet engine ids; None when the file is gone.

<a id="interface-read_only_summary"></a>

**`read_only_summary`** · `src/lib/thread_imports.py:354-372` · function · ×0 files · ×0 uses

```python
def read_only_summary(imported: ImportedThread) -> engine.ThreadSummary | None
```

A read-only import's summary from its original file; None when the file is gone or no session file.

<a id="interface-with_imported"></a>

**`with_imported`** · `src/lib/thread_imports.py:310-321` · function · ×0 files · ×0 uses

```python
def with_imported(summary: engine.ThreadSummary, imported: ImportedThread | None) -> engine.ThreadSummary
```

The summary carrying where its thread was imported from, unchanged for a thread that was not imported.

A continuable import's `updated_at` is the later of the engine's and its original file's last entry time.

<a id="interface-without_projected_history"></a>

**`without_projected_history`** · `src/lib/thread_imports.py:385-391` · function · ×0 files · ×0 uses

```python
def without_projected_history(items: list[engine.Item], imported: ImportedThread | None) -> list[engine.Item]
```

The engine items after the projected copy of the old history; all of them when no end is recorded or found.
