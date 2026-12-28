# `src/lib/model_access/pi_session_files.py`

Reads Pi and OMP session files that are not threads and turns them into thread-view transcripts.

Serves factory agents' sessions, imported history and the lists of terminal sessions; it never writes a file.

Consumes:
- Pi and OMP JSONL session files under the known session roots

Provides:
- The active branch of a session as thread items, its images and its summary facts
- A listing of session files that opens only files whose header it does not yet know, and the one walker over session roots

Invariants:
- Files are only opened for reading
- The listing never remembers a file without a readable header: it is read again at the next call, as its session may still be being written

State:
- Two bounded in-memory caches: where a session file was found, and parsed transcripts
- Unbounded per-process memory of listed headers, per set of roots, rebuilt by each listing so deleted files drop out

Facts:
- A listed header is read again only when the file's inode changed: an in-place rewrite of a header goes unnoticed by the listing, while `read_session_header` always reads the file
- Each listing still walks and stats every top-level session file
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
| [`SessionFacts`](#interface-SessionFacts) | class | ×1 | ×1 | What a session file last says about the session; None where it says nothing. | `src/lib/model_access/pi_session_files.py:57-64` |
| [`SessionHeader`](#interface-SessionHeader) | class | ×1 | ×1 | A session file's header; `title` only where OMP stores one. | `src/lib/model_access/pi_session_files.py:44-53` |
| [`SessionSource`](#interface-SessionSource) | constant | ×1 | ×1 |  | `src/lib/model_access/pi_session_files.py:40` |
| [`SessionTranscript`](#interface-SessionTranscript) | class | ×1 | ×3 |  | `src/lib/model_access/pi_session_files.py:79-82` |
| [`session_files`](#interface-session_files) | function | ×1 | ×1 | Session files under *roots*, those in dependency folders and *skipped_folders* left out. | `src/lib/model_access/pi_session_files.py:327-347` |
| [`ARCHIVE_DIRECTORY_NAME`](#interface-ARCHIVE_DIRECTORY_NAME) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:24` |
| [`FIRST_READ_STEP_BYTES`](#interface-FIRST_READ_STEP_BYTES) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:35` |
| [`SESSION_SUFFIX`](#interface-SESSION_SUFFIX) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:27` |
| [`SessionListing`](#interface-SessionListing) | class | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:68-75` |
| [`StoredImage`](#interface-StoredImage) | class | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:86-88` |
| [`TOP_LEVEL_SESSION_DEPTH`](#interface-TOP_LEVEL_SESSION_DEPTH) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:29` |
| [`ThreadItem`](#interface-ThreadItem) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:39` |
| [`find_session_file`](#interface-find_session_file) | function | ×0 | ×0 | The session file of *session_id*, searched recursively under *roots* in order. | `src/lib/model_access/pi_session_files.py:177-186` |
| [`interactive_session_roots`](#interface-interactive_session_roots) | function | ×0 | ×0 | The live and the archived Pi sessions. | `src/lib/model_access/pi_session_files.py:144-146` |
| [`is_archived_session_file`](#interface-is_archived_session_file) | function | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:200-201` |
| [`is_engine_file`](#interface-is_engine_file) | function | ×0 | ×0 | Whether the file is an engine thread's own, not a session the user ran in a terminal. | `src/lib/model_access/pi_session_files.py:204-207` |
| [`legacy_image_url`](#interface-legacy_image_url) | function | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:554-555` |
| [`list_sessions`](#interface-list_sessions) | function | ×0 | ×0 | Every session under *roots*, the one that changed last first. The runs of subagents are left out. | `src/lib/model_access/pi_session_files.py:210-233` |
| [`read_image`](#interface-read_image) | function | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:311-324` |
| [`read_last_entry_time`](#interface-read_last_entry_time) | function | ×0 | ×0 | `read_session_facts(path).updated_at`, much faster on a long file. | `src/lib/model_access/pi_session_files.py:274-277` |
| [`read_session_facts`](#interface-read_session_facts) | function | ×0 | ×0 |  | `src/lib/model_access/pi_session_files.py:259-271` |
| [`read_session_header`](#interface-read_session_header) | function | ×0 | ×0 | None when the file is no session file. | `src/lib/model_access/pi_session_files.py:159-174` |
| [`read_transcript`](#interface-read_transcript) | function | ×0 | ×0 | The file's current conversation, oldest first, with the same item ids on every read. | `src/lib/model_access/pi_session_files.py:236-250` |
| [`session_roots`](#interface-session_roots) | function | ×0 | ×0 | Every folder that holds Pi or OMP session files, in search order. | `src/lib/model_access/pi_session_files.py:149-156` |

<a id="interface-SessionFacts"></a>

**`SessionFacts`** · `src/lib/model_access/pi_session_files.py:57-64` · class · ×1 files · ×1 uses

```python
class SessionFacts
```

What a session file last says about the session; None where it says nothing.

<a id="interface-SessionHeader"></a>

**`SessionHeader`** · `src/lib/model_access/pi_session_files.py:44-53` · class · ×1 files · ×1 uses

```python
class SessionHeader
```

A session file's header; `title` only where OMP stores one.

<a id="interface-SessionSource"></a>

**`SessionSource`** · `src/lib/model_access/pi_session_files.py:40` · constant · ×1 files · ×1 uses

```python
SessionSource
```

<a id="interface-SessionTranscript"></a>

**`SessionTranscript`** · `src/lib/model_access/pi_session_files.py:79-82` · class · ×1 files · ×3 uses

```python
class SessionTranscript
```

<a id="interface-session_files"></a>

**`session_files`** · `src/lib/model_access/pi_session_files.py:327-347` · function · ×1 files · ×1 uses

```python
def session_files(
    roots: Iterable[Path], max_depth: int | None = None, skipped_folders: Collection[Path] = ()
) -> Iterator[Path]
```

Session files under *roots*, those in dependency folders and *skipped_folders* left out.

*max_depth* counts the path parts below a root.

<a id="interface-ARCHIVE_DIRECTORY_NAME"></a>

**`ARCHIVE_DIRECTORY_NAME`** · `src/lib/model_access/pi_session_files.py:24` · constant · ×0 files · ×0 uses

```python
ARCHIVE_DIRECTORY_NAME
```

<a id="interface-FIRST_READ_STEP_BYTES"></a>

**`FIRST_READ_STEP_BYTES`** · `src/lib/model_access/pi_session_files.py:35` · constant · ×0 files · ×0 uses

```python
FIRST_READ_STEP_BYTES
```

<a id="interface-SESSION_SUFFIX"></a>

**`SESSION_SUFFIX`** · `src/lib/model_access/pi_session_files.py:27` · constant · ×0 files · ×0 uses

```python
SESSION_SUFFIX
```

<a id="interface-SessionListing"></a>

**`SessionListing`** · `src/lib/model_access/pi_session_files.py:68-75` · class · ×0 files · ×0 uses

```python
class SessionListing
```

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/lib/model_access/pi_session_files.py:86-88` · class · ×0 files · ×0 uses

```python
class StoredImage
```

<a id="interface-TOP_LEVEL_SESSION_DEPTH"></a>

**`TOP_LEVEL_SESSION_DEPTH`** · `src/lib/model_access/pi_session_files.py:29` · constant · ×0 files · ×0 uses

```python
TOP_LEVEL_SESSION_DEPTH
```

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/lib/model_access/pi_session_files.py:39` · constant · ×0 files · ×0 uses

```python
ThreadItem
```

<a id="interface-find_session_file"></a>

**`find_session_file`** · `src/lib/model_access/pi_session_files.py:177-186` · function · ×0 files · ×0 uses

```python
def find_session_file(session_id: str, roots: Iterable[Path]) -> Path | None
```

The session file of *session_id*, searched recursively under *roots* in order.

<a id="interface-interactive_session_roots"></a>

**`interactive_session_roots`** · `src/lib/model_access/pi_session_files.py:144-146` · function · ×0 files · ×0 uses

```python
def interactive_session_roots() -> tuple[Path, ...]
```

The live and the archived Pi sessions.

<a id="interface-is_archived_session_file"></a>

**`is_archived_session_file`** · `src/lib/model_access/pi_session_files.py:200-201` · function · ×0 files · ×0 uses

```python
def is_archived_session_file(path: Path) -> bool
```

<a id="interface-is_engine_file"></a>

**`is_engine_file`** · `src/lib/model_access/pi_session_files.py:204-207` · function · ×0 files · ×0 uses

```python
def is_engine_file(listing: SessionListing, roots: Iterable[Path]) -> bool
```

Whether the file is an engine thread's own, not a session the user ran in a terminal.

<a id="interface-legacy_image_url"></a>

**`legacy_image_url`** · `src/lib/model_access/pi_session_files.py:554-555` · function · ×0 files · ×0 uses

```python
def legacy_image_url(session_id: str, entry_id: str, image_index: int) -> str
```

<a id="interface-list_sessions"></a>

**`list_sessions`** · `src/lib/model_access/pi_session_files.py:210-233` · function · ×0 files · ×0 uses

```python
def list_sessions(roots: Iterable[Path]) -> list[SessionListing]
```

Every session under *roots*, the one that changed last first. The runs of subagents are left out.

<a id="interface-read_image"></a>

**`read_image`** · `src/lib/model_access/pi_session_files.py:311-324` · function · ×0 files · ×0 uses

```python
def read_image(path: Path, entry_id: str, image_index: int) -> StoredImage | None
```

<a id="interface-read_last_entry_time"></a>

**`read_last_entry_time`** · `src/lib/model_access/pi_session_files.py:274-277` · function · ×0 files · ×0 uses

```python
def read_last_entry_time(path: Path) -> str | None
```

`read_session_facts(path).updated_at`, much faster on a long file.

<a id="interface-read_session_facts"></a>

**`read_session_facts`** · `src/lib/model_access/pi_session_files.py:259-271` · function · ×0 files · ×0 uses

```python
def read_session_facts(path: Path) -> SessionFacts
```

<a id="interface-read_session_header"></a>

**`read_session_header`** · `src/lib/model_access/pi_session_files.py:159-174` · function · ×0 files · ×0 uses

```python
def read_session_header(path: Path) -> SessionHeader | None
```

None when the file is no session file.

<a id="interface-read_transcript"></a>

**`read_transcript`** · `src/lib/model_access/pi_session_files.py:236-250` · function · ×0 files · ×0 uses

```python
def read_transcript(path: Path, session_id: str) -> SessionTranscript
```

The file's current conversation, oldest first, with the same item ids on every read.

Its images are addresses under the route of *session_id*, whose bytes `read_image` answers.

<a id="interface-session_roots"></a>

**`session_roots`** · `src/lib/model_access/pi_session_files.py:149-156` · function · ×0 files · ×0 uses

```python
def session_roots() -> tuple[Path, ...]
```

Every folder that holds Pi or OMP session files, in search order.
