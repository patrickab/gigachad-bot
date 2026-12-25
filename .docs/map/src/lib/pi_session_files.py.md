# `src/lib/pi_session_files.py`

Reads the session files that terminal Pi and OMP leave on disk, to list and show them in the app.

Users also run the coding agents Pi and OMP in a terminal, outside the app. This file finds those sessions, lists them, and converts a session's log into the same items the app's thread view shows for its own threads. It serves the read-only transcript routes, the workbench and threads imported from such files; the usage report finds its files with the same folder walk.

Consumes:
- Pi and OMP session logs in JSON Lines format under the session roots in the home directory; OMP puts a `title` line before the session header

Provides:
- Listing of top-level sessions, newest change first
- A transcript of the active branch, oldest first, flagged incomplete when a line could not be parsed; each call answers its own copy
- A tool result's `details.patch` as its `diff` and `details.card` as its `card`
- A session's last name, model, thinking level and entry time
- The time of a file's last entry alone, read from the end of the file
- Item ids that stay the same on every read of the same file
- Image bytes for the `/api/threads/legacy/...` URLs the transcript contains
- A walk over session folders that leaves out `.git`, `node_modules`, `.venv` and the folders the caller names

Invariants:
- Session files are only ever opened for reading: a running agent may still be writing them
- Unknown entry types and roles yield no item and never fail the read
- The last entry time read from the end equals the one of the session facts: the last entry in file order with a timestamp, not the largest, the session header left out
- The transcript cache takes the file's inode, size and mtime before reading, so an append during a read is parsed again next time
- A remembered session file is answered only after its header still carries the session id

State:
- Per process: where up to 1024 sessions were found, keyed by session id and roots
- Per process: pickled transcripts up to 64 MiB, keyed by path and session id, least recently used dropped first

Facts:
- A copy of a session appearing in an earlier root goes unnoticed while the remembered file still exists and matches
- Misses are not remembered: an unknown session id walks every root on each lookup
- A transcript whose pickle exceeds the cache limit is not kept and is parsed on every read
- The transcript follows `parentId` back from the last entry, while session facts and image lookup cover every branch
- The listing takes only files at `<root>/<cwd folder>/<file>` or shallower: deeper ones are subagent runs, and several can share one session id; the lookup by id finds deeper files too
- A file lying flat in a root, or one with `importedFrom` in its header, belongs to an engine thread and is not a terminal session
- The listing's change time is the file's modification time, not the time of its last entry
- The listing opens every top-level file's header on each call and keeps no cache
- A search by id checks files named after it first, then reads every other header under the roots
- A file whose first line is longer than 64 KB is not recognised as a session
- Reading a header answers None for an unreadable file; reading the transcript, facts, images or last entry time raises instead
- A tool result is put into its call's item; one whose call is not on the active branch is dropped

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)
- [`src/lib/usage_report.py`](usage_report.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionFacts`](#interface-SessionFacts) | class | ×1 | ×1 | What a session file's entries say about the session as a whole; None where no entry says it. | `src/lib/pi_session_files.py:77-87` |
| [`SessionHeader`](#interface-SessionHeader) | class | ×1 | ×1 | A session file's header line; `title` only where OMP stores one. | `src/lib/pi_session_files.py:61-73` |
| [`SessionSource`](#interface-SessionSource) | constant | ×1 | ×1 |  | `src/lib/pi_session_files.py:57` |
| [`SessionTranscript`](#interface-SessionTranscript) | class | ×1 | ×3 |  | `src/lib/pi_session_files.py:104-106` |
| [`session_files`](#interface-session_files) | function | ×1 | ×1 | Session files under *roots*, those in dependency folders and *skipped_folders* left out. | `src/lib/pi_session_files.py:344-364` |
| [`ARCHIVE_DIRECTORY_NAME`](#interface-ARCHIVE_DIRECTORY_NAME) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:41` |
| [`FIRST_READ_STEP_BYTES`](#interface-FIRST_READ_STEP_BYTES) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:52` |
| [`SESSION_SUFFIX`](#interface-SESSION_SUFFIX) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:44` |
| [`SessionListing`](#interface-SessionListing) | class | ×0 | ×0 | One top-level session file as `list_sessions` answers it. | `src/lib/pi_session_files.py:91-100` |
| [`StoredImage`](#interface-StoredImage) | class | ×0 | ×0 |  | `src/lib/pi_session_files.py:110-112` |
| [`TOP_LEVEL_SESSION_DEPTH`](#interface-TOP_LEVEL_SESSION_DEPTH) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:46` |
| [`ThreadItem`](#interface-ThreadItem) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:56` |
| [`find_session_file`](#interface-find_session_file) | function | ×0 | ×0 | The session file whose header carries *session_id*, searched recursively under *roots* in order. | `src/lib/pi_session_files.py:193-205` |
| [`interactive_session_roots`](#interface-interactive_session_roots) | function | ×0 | ×0 | The live and the archived Pi sessions. | `src/lib/pi_session_files.py:160-162` |
| [`is_archived_session_file`](#interface-is_archived_session_file) | function | ×0 | ×0 |  | `src/lib/pi_session_files.py:218-219` |
| [`is_engine_file`](#interface-is_engine_file) | function | ×0 | ×0 | Whether the file is an engine thread's own, not a session the user ran in a terminal. | `src/lib/pi_session_files.py:222-228` |
| [`legacy_image_url`](#interface-legacy_image_url) | function | ×0 | ×0 |  | `src/lib/pi_session_files.py:572-573` |
| [`list_sessions`](#interface-list_sessions) | function | ×0 | ×0 | Every top-level session file under *roots*, newest change first; files with no session header are left out. | `src/lib/pi_session_files.py:231-240` |
| [`read_image`](#interface-read_image) | function | ×0 | ×0 | The *image_index*-th image part of the entry *entry_id* (any branch), None when absent. | `src/lib/pi_session_files.py:327-341` |
| [`read_last_entry_time`](#interface-read_last_entry_time) | function | ×0 | ×0 | `read_session_facts(path).updated_at`, without reading more of the file's end than it takes. | `src/lib/pi_session_files.py:290-293` |
| [`read_session_facts`](#interface-read_session_facts) | function | ×0 | ×0 | The file's last name, model, thinking level and entry time, over every entry in file order. | `src/lib/pi_session_files.py:274-287` |
| [`read_session_header`](#interface-read_session_header) | function | ×0 | ×0 | The header of a Pi or OMP session file, None when the file is no session file. | `src/lib/pi_session_files.py:175-190` |
| [`read_transcript`](#interface-read_transcript) | function | ×0 | ×0 | The items of the file's active branch, oldest first; *session_id* builds the image URLs. | `src/lib/pi_session_files.py:254-265` |
| [`session_roots`](#interface-session_roots) | function | ×0 | ×0 | Every folder that holds Pi or OMP session files, in search order. | `src/lib/pi_session_files.py:165-172` |

<a id="interface-SessionFacts"></a>

**`SessionFacts`** · `src/lib/pi_session_files.py:77-87` · class · ×1 files · ×1 uses

```python
class SessionFacts
```

What a session file's entries say about the session as a whole; None where no entry says it.

`name` is Pi's last `session_info` name, `model` the last model change as `provider/id`, `thinking` the last
thinking level and `updated_at` the last entry's timestamp.

<a id="interface-SessionHeader"></a>

**`SessionHeader`** · `src/lib/pi_session_files.py:61-73` · class · ×1 files · ×1 uses

```python
class SessionHeader
```

A session file's header line; `title` only where OMP stores one.

`imported_from` is set on an engine's own copy of an imported session (it names the original there): that copy is
a thread's file, never a session of the user's.

<a id="interface-SessionSource"></a>

**`SessionSource`** · `src/lib/pi_session_files.py:57` · constant · ×1 files · ×1 uses

```python
SessionSource
```

<a id="interface-SessionTranscript"></a>

**`SessionTranscript`** · `src/lib/pi_session_files.py:104-106` · class · ×1 files · ×3 uses

```python
class SessionTranscript
```

<a id="interface-session_files"></a>

**`session_files`** · `src/lib/pi_session_files.py:344-364` · function · ×1 files · ×1 uses

```python
def session_files(
    roots: Iterable[Path], max_depth: int | None = None, skipped_folders: Collection[Path] = ()
) -> Iterator[Path]
```

Session files under *roots*, those in dependency folders and *skipped_folders* left out.

With *max_depth*, only files at most that many path parts below a root.

<a id="interface-ARCHIVE_DIRECTORY_NAME"></a>

**`ARCHIVE_DIRECTORY_NAME`** · `src/lib/pi_session_files.py:41` · constant · ×0 files · ×0 uses

```python
ARCHIVE_DIRECTORY_NAME
```

<a id="interface-FIRST_READ_STEP_BYTES"></a>

**`FIRST_READ_STEP_BYTES`** · `src/lib/pi_session_files.py:52` · constant · ×0 files · ×0 uses

```python
FIRST_READ_STEP_BYTES
```

<a id="interface-SESSION_SUFFIX"></a>

**`SESSION_SUFFIX`** · `src/lib/pi_session_files.py:44` · constant · ×0 files · ×0 uses

```python
SESSION_SUFFIX
```

<a id="interface-SessionListing"></a>

**`SessionListing`** · `src/lib/pi_session_files.py:91-100` · class · ×0 files · ×0 uses

```python
class SessionListing
```

One top-level session file as `list_sessions` answers it.

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/lib/pi_session_files.py:110-112` · class · ×0 files · ×0 uses

```python
class StoredImage
```

<a id="interface-TOP_LEVEL_SESSION_DEPTH"></a>

**`TOP_LEVEL_SESSION_DEPTH`** · `src/lib/pi_session_files.py:46` · constant · ×0 files · ×0 uses

```python
TOP_LEVEL_SESSION_DEPTH
```

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/lib/pi_session_files.py:56` · constant · ×0 files · ×0 uses

```python
ThreadItem
```

<a id="interface-find_session_file"></a>

**`find_session_file`** · `src/lib/pi_session_files.py:193-205` · function · ×0 files · ×0 uses

```python
def find_session_file(session_id: str, roots: Iterable[Path]) -> Path | None
```

The session file whose header carries *session_id*, searched recursively under *roots* in order.

The file name usually ends in the id, so those files are checked first; every other header is the fallback.

<a id="interface-interactive_session_roots"></a>

**`interactive_session_roots`** · `src/lib/pi_session_files.py:160-162` · function · ×0 files · ×0 uses

```python
def interactive_session_roots() -> tuple[Path, ...]
```

The live and the archived Pi sessions.

<a id="interface-is_archived_session_file"></a>

**`is_archived_session_file`** · `src/lib/pi_session_files.py:218-219` · function · ×0 files · ×0 uses

```python
def is_archived_session_file(path: Path) -> bool
```

<a id="interface-is_engine_file"></a>

**`is_engine_file`** · `src/lib/pi_session_files.py:222-228` · function · ×0 files · ×0 uses

```python
def is_engine_file(listing: SessionListing, roots: Iterable[Path]) -> bool
```

Whether the file is an engine thread's own, not a session the user ran in a terminal.

Files lying flat in a root were written by an earlier engine (with `--session-dir`), while terminal Pi and OMP
always nest a session under its cwd directory; an imported session's copy names its original in `importedFrom`.

<a id="interface-legacy_image_url"></a>

**`legacy_image_url`** · `src/lib/pi_session_files.py:572-573` · function · ×0 files · ×0 uses

```python
def legacy_image_url(session_id: str, entry_id: str, image_index: int) -> str
```

<a id="interface-list_sessions"></a>

**`list_sessions`** · `src/lib/pi_session_files.py:231-240` · function · ×0 files · ×0 uses

```python
def list_sessions(roots: Iterable[Path]) -> list[SessionListing]
```

Every top-level session file under *roots*, newest change first; files with no session header are left out.

Pi and OMP keep a session at `<root>/<cwd-dir>/<file>`; deeper files are subagent runs of a session
(OMP `<session-dir>/<Agent>.jsonl`, pi-subagents `.../run-0/session.jsonl`), and several share one
session id, so they are no sessions of their own.

<a id="interface-read_image"></a>

**`read_image`** · `src/lib/pi_session_files.py:327-341` · function · ×0 files · ×0 uses

```python
def read_image(path: Path, entry_id: str, image_index: int) -> StoredImage | None
```

The *image_index*-th image part of the entry *entry_id* (any branch), None when absent.

<a id="interface-read_last_entry_time"></a>

**`read_last_entry_time`** · `src/lib/pi_session_files.py:290-293` · function · ×0 files · ×0 uses

```python
def read_last_entry_time(path: Path) -> str | None
```

`read_session_facts(path).updated_at`, without reading more of the file's end than it takes.

<a id="interface-read_session_facts"></a>

**`read_session_facts`** · `src/lib/pi_session_files.py:274-287` · function · ×0 files · ×0 uses

```python
def read_session_facts(path: Path) -> SessionFacts
```

The file's last name, model, thinking level and entry time, over every entry in file order.

<a id="interface-read_session_header"></a>

**`read_session_header`** · `src/lib/pi_session_files.py:175-190` · function · ×0 files · ×0 uses

```python
def read_session_header(path: Path) -> SessionHeader | None
```

The header of a Pi or OMP session file, None when the file is no session file.

<a id="interface-read_transcript"></a>

**`read_transcript`** · `src/lib/pi_session_files.py:254-265` · function · ×0 files · ×0 uses

```python
def read_transcript(path: Path, session_id: str) -> SessionTranscript
```

The items of the file's active branch, oldest first; *session_id* builds the image URLs.

<a id="interface-session_roots"></a>

**`session_roots`** · `src/lib/pi_session_files.py:165-172` · function · ×0 files · ×0 uses

```python
def session_roots() -> tuple[Path, ...]
```

Every folder that holds Pi or OMP session files, in search order.
