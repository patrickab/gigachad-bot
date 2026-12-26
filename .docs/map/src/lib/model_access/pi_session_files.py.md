# `src/lib/model_access/pi_session_files.py`

Reads Pi and OMP session files that are not threads and turns them into thread-view transcripts.

Serves factory agents' sessions, imported history and the lists of terminal sessions; it never writes a file.

Consumes:
- Pi and OMP JSONL session files under the known session roots

Provides:
- The active branch of a session as thread items, its images and its summary facts
- A listing of session files and the one walker over session roots

Invariants:
- Files are only opened for reading

State:
- Two bounded in-memory caches: where a session file was found, and parsed transcripts

Facts:
- A transcript is parsed again only when the file's inode, size or mtime changed, and each call answers a fresh copy of the whole transcript
- A transcript answer holds every item of the branch with whole tool outputs: there is no paging or cursor

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/config.py`](../../config.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/lib/model_access/usage_report.py`](usage_report.py.md)
- [`src/lib/threads/thread_imports.py`](../threads/thread_imports.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionFacts`](#interface-SessionFacts) | class | ×1 | ×1 | What a session file's entries say about the session as a whole; None where no entry says it. | `src/lib/model_access/pi_session_files.py:77-87` |
| [`SessionHeader`](#interface-SessionHeader) | class | ×1 | ×1 | A session file's header line; `title` only where OMP stores one. | `src/lib/model_access/pi_session_files.py:61-73` |
| [`SessionSource`](#interface-SessionSource) | constant | ×1 | ×1 |  | `src/lib/model_access/pi_session_files.py:57` |
| [`SessionTranscript`](#interface-SessionTranscript) | class | ×1 | ×3 |  | `src/lib/model_access/pi_session_files.py:104-106` |
| [`session_files`](#interface-session_files) | function | ×1 | ×1 | Session files under *roots*, those in dependency folders and *skipped_folders* left out. | `src/lib/model_access/pi_session_files.py:344-364` |
| [`ARCHIVE_DIRECTORY_NAME`](#interface-ARCHIVE_DIRECTORY_NAME) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:41` |
| [`FIRST_READ_STEP_BYTES`](#interface-FIRST_READ_STEP_BYTES) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:52` |
| [`SESSION_SUFFIX`](#interface-SESSION_SUFFIX) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:44` |
| [`SessionListing`](#interface-SessionListing) | class | ×0 | ×0 | One top-level session file as `list_sessions` answers it. | `src/lib/model_access/pi_session_files.py:91-100` |
| [`StoredImage`](#interface-StoredImage) | class | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:110-112` |
| [`TOP_LEVEL_SESSION_DEPTH`](#interface-TOP_LEVEL_SESSION_DEPTH) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:46` |
| [`ThreadItem`](#interface-ThreadItem) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:56` |
| [`find_session_file`](#interface-find_session_file) | function | ×0 | ×0 | The session file whose header carries *session_id*, searched recursively under *roots* in order. | `src/lib/model_access/pi_session_files.py:193-205` |
| [`interactive_session_roots`](#interface-interactive_session_roots) | function | ×0 | ×0 | The live and the archived Pi sessions. | `src/lib/model_access/pi_session_files.py:160-162` |
| [`is_archived_session_file`](#interface-is_archived_session_file) | function | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:218-219` |
| [`is_engine_file`](#interface-is_engine_file) | function | ×0 | ×0 | Whether the file is an engine thread's own, not a session the user ran in a terminal. | `src/lib/model_access/pi_session_files.py:222-228` |
| [`legacy_image_url`](#interface-legacy_image_url) | function | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:572-573` |
| [`list_sessions`](#interface-list_sessions) | function | ×0 | ×0 | Every top-level session file under *roots*, newest change first; files with no session header are left out. | `src/lib/model_access/pi_session_files.py:231-240` |
| [`read_image`](#interface-read_image) | function | ×0 | ×0 | The *image_index*-th image part of the entry *entry_id* (any branch), None when absent. | `src/lib/model_access/pi_session_files.py:327-341` |
| [`read_last_entry_time`](#interface-read_last_entry_time) | function | ×0 | ×0 | `read_session_facts(path).updated_at`, without reading more of the file's end than it takes. | `src/lib/model_access/pi_session_files.py:290-293` |
| [`read_session_facts`](#interface-read_session_facts) | function | ×0 | ×0 | The file's last name, model, thinking level and entry time, over every entry in file order. | `src/lib/model_access/pi_session_files.py:274-287` |
| [`read_session_header`](#interface-read_session_header) | function | ×0 | ×0 | The header of a Pi or OMP session file, None when the file is no session file. | `src/lib/model_access/pi_session_files.py:175-190` |
| [`read_transcript`](#interface-read_transcript) | function | ×0 | ×0 | The items of the file's active branch, oldest first; *session_id* builds the image URLs. | `src/lib/model_access/pi_session_files.py:254-265` |
| [`session_roots`](#interface-session_roots) | function | ×0 | ×0 | Every folder that holds Pi or OMP session files, in search order. | `src/lib/model_access/pi_session_files.py:165-172` |

<a id="interface-SessionFacts"></a>

**`SessionFacts`** · `src/lib/model_access/pi_session_files.py:77-87` · class · ×1 files · ×1 uses

```python
class SessionFacts
```

What a session file's entries say about the session as a whole; None where no entry says it.

`name` is Pi's last `session_info` name, `model` the last model change as `provider/id`, `thinking` the last
thinking level and `updated_at` the last entry's timestamp.

<a id="interface-SessionHeader"></a>

**`SessionHeader`** · `src/lib/model_access/pi_session_files.py:61-73` · class · ×1 files · ×1 uses

```python
class SessionHeader
```

A session file's header line; `title` only where OMP stores one.

`imported_from` is set on an engine's own copy of an imported session (it names the original there): that copy is
a thread's file, never a session of the user's.

<a id="interface-SessionSource"></a>

**`SessionSource`** · `src/lib/model_access/pi_session_files.py:57` · constant · ×1 files · ×1 uses

```python
SessionSource
```

<a id="interface-SessionTranscript"></a>

**`SessionTranscript`** · `src/lib/model_access/pi_session_files.py:104-106` · class · ×1 files · ×3 uses

```python
class SessionTranscript
```

<a id="interface-session_files"></a>

**`session_files`** · `src/lib/model_access/pi_session_files.py:344-364` · function · ×1 files · ×1 uses

```python
def session_files(
    roots: Iterable[Path], max_depth: int | None = None, skipped_folders: Collection[Path] = ()
) -> Iterator[Path]
```

Session files under *roots*, those in dependency folders and *skipped_folders* left out.

With *max_depth*, only files at most that many path parts below a root.

<a id="interface-ARCHIVE_DIRECTORY_NAME"></a>

**`ARCHIVE_DIRECTORY_NAME`** · `src/lib/model_access/pi_session_files.py:41` · constant · ×0 files · ×0 uses

```python
ARCHIVE_DIRECTORY_NAME
```

<a id="interface-FIRST_READ_STEP_BYTES"></a>

**`FIRST_READ_STEP_BYTES`** · `src/lib/model_access/pi_session_files.py:52` · constant · ×0 files · ×0 uses

```python
FIRST_READ_STEP_BYTES
```

<a id="interface-SESSION_SUFFIX"></a>

**`SESSION_SUFFIX`** · `src/lib/model_access/pi_session_files.py:44` · constant · ×0 files · ×0 uses

```python
SESSION_SUFFIX
```

<a id="interface-SessionListing"></a>

**`SessionListing`** · `src/lib/model_access/pi_session_files.py:91-100` · class · ×0 files · ×0 uses

```python
class SessionListing
```

One top-level session file as `list_sessions` answers it.

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/lib/model_access/pi_session_files.py:110-112` · class · ×0 files · ×0 uses

```python
class StoredImage
```

<a id="interface-TOP_LEVEL_SESSION_DEPTH"></a>

**`TOP_LEVEL_SESSION_DEPTH`** · `src/lib/model_access/pi_session_files.py:46` · constant · ×0 files · ×0 uses

```python
TOP_LEVEL_SESSION_DEPTH
```

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/lib/model_access/pi_session_files.py:56` · constant · ×0 files · ×0 uses

```python
ThreadItem
```

<a id="interface-find_session_file"></a>

**`find_session_file`** · `src/lib/model_access/pi_session_files.py:193-205` · function · ×0 files · ×0 uses

```python
def find_session_file(session_id: str, roots: Iterable[Path]) -> Path | None
```

The session file whose header carries *session_id*, searched recursively under *roots* in order.

The file name usually ends in the id, so those files are checked first; every other header is the fallback.

<a id="interface-interactive_session_roots"></a>

**`interactive_session_roots`** · `src/lib/model_access/pi_session_files.py:160-162` · function · ×0 files · ×0 uses

```python
def interactive_session_roots() -> tuple[Path, ...]
```

The live and the archived Pi sessions.

<a id="interface-is_archived_session_file"></a>

**`is_archived_session_file`** · `src/lib/model_access/pi_session_files.py:218-219` · function · ×0 files · ×0 uses

```python
def is_archived_session_file(path: Path) -> bool
```

<a id="interface-is_engine_file"></a>

**`is_engine_file`** · `src/lib/model_access/pi_session_files.py:222-228` · function · ×0 files · ×0 uses

```python
def is_engine_file(listing: SessionListing, roots: Iterable[Path]) -> bool
```

Whether the file is an engine thread's own, not a session the user ran in a terminal.

Files lying flat in a root were written by an earlier engine (with `--session-dir`), while terminal Pi and OMP
always nest a session under its cwd directory; an imported session's copy names its original in `importedFrom`.

<a id="interface-legacy_image_url"></a>

**`legacy_image_url`** · `src/lib/model_access/pi_session_files.py:572-573` · function · ×0 files · ×0 uses

```python
def legacy_image_url(session_id: str, entry_id: str, image_index: int) -> str
```

<a id="interface-list_sessions"></a>

**`list_sessions`** · `src/lib/model_access/pi_session_files.py:231-240` · function · ×0 files · ×0 uses

```python
def list_sessions(roots: Iterable[Path]) -> list[SessionListing]
```

Every top-level session file under *roots*, newest change first; files with no session header are left out.

Pi and OMP keep a session at `<root>/<cwd-dir>/<file>`; deeper files are subagent runs of a session
(OMP `<session-dir>/<Agent>.jsonl`, pi-subagents `.../run-0/session.jsonl`), and several share one
session id, so they are no sessions of their own.

<a id="interface-read_image"></a>

**`read_image`** · `src/lib/model_access/pi_session_files.py:327-341` · function · ×0 files · ×0 uses

```python
def read_image(path: Path, entry_id: str, image_index: int) -> StoredImage | None
```

The *image_index*-th image part of the entry *entry_id* (any branch), None when absent.

<a id="interface-read_last_entry_time"></a>

**`read_last_entry_time`** · `src/lib/model_access/pi_session_files.py:290-293` · function · ×0 files · ×0 uses

```python
def read_last_entry_time(path: Path) -> str | None
```

`read_session_facts(path).updated_at`, without reading more of the file's end than it takes.

<a id="interface-read_session_facts"></a>

**`read_session_facts`** · `src/lib/model_access/pi_session_files.py:274-287` · function · ×0 files · ×0 uses

```python
def read_session_facts(path: Path) -> SessionFacts
```

The file's last name, model, thinking level and entry time, over every entry in file order.

<a id="interface-read_session_header"></a>

**`read_session_header`** · `src/lib/model_access/pi_session_files.py:175-190` · function · ×0 files · ×0 uses

```python
def read_session_header(path: Path) -> SessionHeader | None
```

The header of a Pi or OMP session file, None when the file is no session file.

<a id="interface-read_transcript"></a>

**`read_transcript`** · `src/lib/model_access/pi_session_files.py:254-265` · function · ×0 files · ×0 uses

```python
def read_transcript(path: Path, session_id: str) -> SessionTranscript
```

The items of the file's active branch, oldest first; *session_id* builds the image URLs.

<a id="interface-session_roots"></a>

**`session_roots`** · `src/lib/model_access/pi_session_files.py:165-172` · function · ×0 files · ×0 uses

```python
def session_roots() -> tuple[Path, ...]
```

Every folder that holds Pi or OMP session files, in search order.
