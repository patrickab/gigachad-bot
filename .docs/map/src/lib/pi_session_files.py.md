# `src/lib/pi_session_files.py`

Reads the session files that terminal Pi and OMP leave on disk, to list and show them in the app

Users also run the coding agents Pi and OMP in a terminal, outside the app. This file finds those sessions, lists them, and converts a session's log into the same items the app's thread view shows for its own threads. It serves the read-only transcript routes, the workbench, threads imported from such files and the adoption of terminal sessions as threads; the usage report finds its files with the same folder walk.

Consumes:
- Pi and OMP session logs in JSON Lines format under the session roots in the home directory; OMP puts a `title` line before the session header

Provides:
- Listing of top-level sessions, newest change first
- A transcript of the active branch, oldest first, flagged incomplete when a line could not be parsed
- The time of a file's last entry, read from the end of the file without parsing the rest
- Item ids that stay the same on every read of the same file
- Image bytes for the `/api/threads/legacy/...` URLs the transcript contains
- A walk over session folders that leaves out `.git`, `node_modules`, `.venv` and the folders the caller names

Invariants:
- Session files are only ever opened for reading: a running agent may still be writing them
- Unknown entry types yield no item and never fail the read
- The last entry time read from the end equals the one of the session facts: the last entry in file order with a timestamp, not the largest, the session header left out

Facts:
- The listing opens every file's header on each call and keeps no cache; walking the folders costs about twice as much as the headers
- Finding a session walks the roots in order until a file named after the id turns up, the factory's release folders included; a transcript poll repeats that walk each time and it costs far more than reading the file
- The transcript follows `parentId` back from the last entry, while session facts and image lookup cover every branch
- Only files at `<root>/<cwd folder>/<file>` or shallower count as sessions: deeper ones are subagent runs, and several can share one session id
- A file lying flat in a root, or one with `importedFrom` in its header, belongs to an engine thread and is not a terminal session
- Finding a session by id checks files named after it first, then falls back to reading every other header under the roots
- A tool result whose call is not on the active branch is dropped

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionSource`](#interface-SessionSource) | constant | ×1 | ×1 |  | `src/lib/pi_session_files.py:51` |
| [`SessionTranscript`](#interface-SessionTranscript) | class | ×1 | ×3 |  | `src/lib/pi_session_files.py:108-110` |
| [`ARCHIVE_DIRECTORY_NAME`](#interface-ARCHIVE_DIRECTORY_NAME) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:39` |
| [`FIRST_PROMPT_CHARS`](#interface-FIRST_PROMPT_CHARS) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:182` |
| [`SESSION_ROOTS`](#interface-SESSION_ROOTS) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:32-38` |
| [`SESSION_SUFFIX`](#interface-SESSION_SUFFIX) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:42` |
| [`SessionFacts`](#interface-SessionFacts) | class | ×0 | ×0 | What a session file's entries say about the session as a whole; None where no entry says it. | `src/lib/pi_session_files.py:71-81` |
| [`SessionHeader`](#interface-SessionHeader) | class | ×0 | ×0 | A session file's header line; `title` only where OMP stores one. | `src/lib/pi_session_files.py:55-67` |
| [`SessionListing`](#interface-SessionListing) | class | ×0 | ×0 | One top-level session file as `list_sessions` answers it. | `src/lib/pi_session_files.py:85-104` |
| [`StoredImage`](#interface-StoredImage) | class | ×0 | ×0 |  | `src/lib/pi_session_files.py:114-116` |
| [`TOP_LEVEL_SESSION_DEPTH`](#interface-TOP_LEVEL_SESSION_DEPTH) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:44` |
| [`ThreadItem`](#interface-ThreadItem) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:50` |
| [`find_session_file`](#interface-find_session_file) | function | ×0 | ×0 | The session file whose header carries *session_id*, searched recursively under *roots* in order. | `src/lib/pi_session_files.py:137-148` |
| [`is_archived_session_file`](#interface-is_archived_session_file) | function | ×0 | ×0 |  | `src/lib/pi_session_files.py:151-152` |
| [`is_engine_file`](#interface-is_engine_file) | function | ×0 | ×0 | Whether the file is an engine thread's own, not a session the user ran in a terminal. | `src/lib/pi_session_files.py:155-161` |
| [`legacy_image_url`](#interface-legacy_image_url) | function | ×0 | ×0 |  | `src/lib/pi_session_files.py:514-515` |
| [`list_sessions`](#interface-list_sessions) | function | ×0 | ×0 | Every top-level session file under *roots*, newest change first; files with no session header are left out. | `src/lib/pi_session_files.py:164-173` |
| [`read_image`](#interface-read_image) | function | ×0 | ×0 | The *image_index*-th image part of the entry *entry_id* (any branch), None when absent. | `src/lib/pi_session_files.py:286-300` |
| [`read_session_facts`](#interface-read_session_facts) | function | ×0 | ×0 | The file's last name, model, thinking level and entry time, over every entry in file order. | `src/lib/pi_session_files.py:259-274` |
| [`read_session_header`](#interface-read_session_header) | function | ×0 | ×0 | The header of a Pi or OMP session file, None when the file is no session file. | `src/lib/pi_session_files.py:119-134` |
| [`read_transcript`](#interface-read_transcript) | function | ×0 | ×0 | The items of the file's active branch, oldest first; *session_id* builds the image URLs. | `src/lib/pi_session_files.py:252-256` |

<a id="interface-SessionSource"></a>

**`SessionSource`** · `src/lib/pi_session_files.py:51` · constant · ×1 files · ×1 uses

```python
SessionSource
```

<a id="interface-SessionTranscript"></a>

**`SessionTranscript`** · `src/lib/pi_session_files.py:108-110` · class · ×1 files · ×3 uses

```python
class SessionTranscript
```

<a id="interface-ARCHIVE_DIRECTORY_NAME"></a>

**`ARCHIVE_DIRECTORY_NAME`** · `src/lib/pi_session_files.py:39` · constant · ×0 files · ×0 uses

```python
ARCHIVE_DIRECTORY_NAME
```

<a id="interface-FIRST_PROMPT_CHARS"></a>

**`FIRST_PROMPT_CHARS`** · `src/lib/pi_session_files.py:182` · constant · ×0 files · ×0 uses

```python
FIRST_PROMPT_CHARS
```

<a id="interface-SESSION_ROOTS"></a>

**`SESSION_ROOTS`** · `src/lib/pi_session_files.py:32-38` · constant · ×0 files · ×0 uses

```python
SESSION_ROOTS: tuple[Path, ...]
```

<a id="interface-SESSION_SUFFIX"></a>

**`SESSION_SUFFIX`** · `src/lib/pi_session_files.py:42` · constant · ×0 files · ×0 uses

```python
SESSION_SUFFIX
```

<a id="interface-SessionFacts"></a>

**`SessionFacts`** · `src/lib/pi_session_files.py:71-81` · class · ×0 files · ×0 uses

```python
class SessionFacts
```

What a session file's entries say about the session as a whole; None where no entry says it.

`name` is Pi's last `session_info` name, `model` the last model change as `provider/id`, `thinking` the last
thinking level and `updated_at` the last entry's timestamp.

<a id="interface-SessionHeader"></a>

**`SessionHeader`** · `src/lib/pi_session_files.py:55-67` · class · ×0 files · ×0 uses

```python
class SessionHeader
```

A session file's header line; `title` only where OMP stores one.

`imported_from` is set on an engine's own copy of an imported session (it names the original there): that copy is
a thread's file, never a session of the user's.

<a id="interface-SessionListing"></a>

**`SessionListing`** · `src/lib/pi_session_files.py:85-104` · class · ×0 files · ×0 uses

```python
class SessionListing
```

One top-level session file as `list_sessions` answers it.

`name` is Pi's last `session_info` name, `first_prompt` the start of its first user message.

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/lib/pi_session_files.py:114-116` · class · ×0 files · ×0 uses

```python
class StoredImage
```

<a id="interface-TOP_LEVEL_SESSION_DEPTH"></a>

**`TOP_LEVEL_SESSION_DEPTH`** · `src/lib/pi_session_files.py:44` · constant · ×0 files · ×0 uses

```python
TOP_LEVEL_SESSION_DEPTH
```

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/lib/pi_session_files.py:50` · constant · ×0 files · ×0 uses

```python
ThreadItem
```

<a id="interface-find_session_file"></a>

**`find_session_file`** · `src/lib/pi_session_files.py:137-148` · function · ×0 files · ×0 uses

```python
def find_session_file(session_id: str, roots: Iterable[Path] = SESSION_ROOTS) -> Path | None
```

The session file whose header carries *session_id*, searched recursively under *roots* in order.

The file name usually ends in the id, so those files are checked first; every other header is the fallback.

<a id="interface-is_archived_session_file"></a>

**`is_archived_session_file`** · `src/lib/pi_session_files.py:151-152` · function · ×0 files · ×0 uses

```python
def is_archived_session_file(path: Path) -> bool
```

<a id="interface-is_engine_file"></a>

**`is_engine_file`** · `src/lib/pi_session_files.py:155-161` · function · ×0 files · ×0 uses

```python
def is_engine_file(listing: SessionListing, roots: Iterable[Path]) -> bool
```

Whether the file is an engine thread's own, not a session the user ran in a terminal.

Files lying flat in a root were written by an earlier engine (with `--session-dir`), while terminal Pi and OMP
always nest a session under its cwd directory; an imported session's copy names its original in `importedFrom`.

<a id="interface-legacy_image_url"></a>

**`legacy_image_url`** · `src/lib/pi_session_files.py:514-515` · function · ×0 files · ×0 uses

```python
def legacy_image_url(session_id: str, entry_id: str, image_index: int) -> str
```

<a id="interface-list_sessions"></a>

**`list_sessions`** · `src/lib/pi_session_files.py:164-173` · function · ×0 files · ×0 uses

```python
def list_sessions(roots: Iterable[Path]) -> list[SessionListing]
```

Every top-level session file under *roots*, newest change first; files with no session header are left out.

Pi and OMP keep a session at `<root>/<cwd-dir>/<file>`; deeper files are subagent runs of a session
(OMP `<session-dir>/<Agent>.jsonl`, pi-subagents `.../run-0/session.jsonl`), and several share one
session id, so they are no sessions of their own.

<a id="interface-read_image"></a>

**`read_image`** · `src/lib/pi_session_files.py:286-300` · function · ×0 files · ×0 uses

```python
def read_image(path: Path, entry_id: str, image_index: int) -> StoredImage | None
```

The *image_index*-th image part of the entry *entry_id* (any branch), None when absent.

<a id="interface-read_session_facts"></a>

**`read_session_facts`** · `src/lib/pi_session_files.py:259-274` · function · ×0 files · ×0 uses

```python
def read_session_facts(path: Path) -> SessionFacts
```

The file's last name, model, thinking level and entry time, over every entry in file order.

<a id="interface-read_session_header"></a>

**`read_session_header`** · `src/lib/pi_session_files.py:119-134` · function · ×0 files · ×0 uses

```python
def read_session_header(path: Path) -> SessionHeader | None
```

The header of a Pi or OMP session file, None when the file is no session file.

<a id="interface-read_transcript"></a>

**`read_transcript`** · `src/lib/pi_session_files.py:252-256` · function · ×0 files · ×0 uses

```python
def read_transcript(path: Path, session_id: str) -> SessionTranscript
```

The items of the file's active branch, oldest first; *session_id* builds the image URLs.
