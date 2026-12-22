# `src/lib/pi_session_files.py`

Read-only transcripts of Pi and OMP session files that are not threads (contract legacy-session-transcript).

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionHeader`](#interface-SessionHeader) | class | ×1 | ×1 | A session file's header line; `title` only where OMP stores one. | `src/lib/pi_session_files.py:59-71` |
| [`SessionSource`](#interface-SessionSource) | constant | ×1 | ×2 |  | `src/lib/pi_session_files.py:55` |
| [`SessionTranscript`](#interface-SessionTranscript) | class | ×1 | ×3 |  | `src/lib/pi_session_files.py:112-114` |
| [`ARCHIVE_DIRECTORY_NAME`](#interface-ARCHIVE_DIRECTORY_NAME) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:43` |
| [`FIRST_PROMPT_CHARS`](#interface-FIRST_PROMPT_CHARS) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:186` |
| [`INTERACTIVE_SESSION_ROOTS`](#interface-INTERACTIVE_SESSION_ROOTS) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:42` |
| [`SESSION_ROOTS`](#interface-SESSION_ROOTS) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:34-40` |
| [`SESSION_SUFFIX`](#interface-SESSION_SUFFIX) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:46` |
| [`SessionFacts`](#interface-SessionFacts) | class | ×0 | ×0 | What a session file's entries say about the session as a whole; None where no entry says it. | `src/lib/pi_session_files.py:75-85` |
| [`SessionListing`](#interface-SessionListing) | class | ×0 | ×0 | One session file as the import picker shows it. | `src/lib/pi_session_files.py:89-108` |
| [`StoredImage`](#interface-StoredImage) | class | ×0 | ×0 |  | `src/lib/pi_session_files.py:118-120` |
| [`TOP_LEVEL_SESSION_DEPTH`](#interface-TOP_LEVEL_SESSION_DEPTH) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:48` |
| [`ThreadItem`](#interface-ThreadItem) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:54` |
| [`find_session_file`](#interface-find_session_file) | function | ×0 | ×0 | The session file whose header carries *session_id*, searched recursively under *roots* in order. | `src/lib/pi_session_files.py:141-152` |
| [`is_archived_session_file`](#interface-is_archived_session_file) | function | ×0 | ×0 |  | `src/lib/pi_session_files.py:155-156` |
| [`is_engine_file`](#interface-is_engine_file) | function | ×0 | ×0 | Whether the file is a t3 engine thread's own, not a session the user ran in a terminal. | `src/lib/pi_session_files.py:159-165` |
| [`legacy_image_url`](#interface-legacy_image_url) | function | ×0 | ×0 |  | `src/lib/pi_session_files.py:588-589` |
| [`list_sessions`](#interface-list_sessions) | function | ×0 | ×0 | Every top-level session file under *roots*, newest change first; files with no session header are left out. | `src/lib/pi_session_files.py:168-177` |
| [`read_image`](#interface-read_image) | function | ×0 | ×0 | The *image_index*-th image part of the entry *entry_id* (any branch), None when absent. | `src/lib/pi_session_files.py:360-374` |
| [`read_session_facts`](#interface-read_session_facts) | function | ×0 | ×0 | The file's last name, model, thinking level and entry time, over every entry in file order. | `src/lib/pi_session_files.py:333-348` |
| [`read_session_header`](#interface-read_session_header) | function | ×0 | ×0 | The header of a Pi or OMP session file, None when the file is no session file. | `src/lib/pi_session_files.py:123-138` |
| [`read_transcript`](#interface-read_transcript) | function | ×0 | ×0 | The items of the file's active branch, oldest first; *session_id* builds the image URLs. | `src/lib/pi_session_files.py:326-330` |
| [`to_pi_format`](#interface-to_pi_format) | function | ×0 | ×0 | The OMP session *path* as Pi JSONL; raises ValueError when it has no session header. | `src/lib/pi_session_files.py:274-305` |

<a id="interface-SessionHeader"></a>

**`SessionHeader`** · `src/lib/pi_session_files.py:59-71` · class · ×1 files · ×1 uses

```python
class SessionHeader
```

A session file's header line; `title` only where OMP stores one.

`imported_from` is set on the engine's own copy of an imported session (harness-bridge `importNative` names the
original there): that copy is a thread's file, never a session of the user's.

<a id="interface-SessionSource"></a>

**`SessionSource`** · `src/lib/pi_session_files.py:55` · constant · ×1 files · ×2 uses

```python
SessionSource
```

<a id="interface-SessionTranscript"></a>

**`SessionTranscript`** · `src/lib/pi_session_files.py:112-114` · class · ×1 files · ×3 uses

```python
class SessionTranscript
```

<a id="interface-ARCHIVE_DIRECTORY_NAME"></a>

**`ARCHIVE_DIRECTORY_NAME`** · `src/lib/pi_session_files.py:43` · constant · ×0 files · ×0 uses

```python
ARCHIVE_DIRECTORY_NAME
```

<a id="interface-FIRST_PROMPT_CHARS"></a>

**`FIRST_PROMPT_CHARS`** · `src/lib/pi_session_files.py:186` · constant · ×0 files · ×0 uses

```python
FIRST_PROMPT_CHARS
```

<a id="interface-INTERACTIVE_SESSION_ROOTS"></a>

**`INTERACTIVE_SESSION_ROOTS`** · `src/lib/pi_session_files.py:42` · constant · ×0 files · ×0 uses

```python
INTERACTIVE_SESSION_ROOTS
```

<a id="interface-SESSION_ROOTS"></a>

**`SESSION_ROOTS`** · `src/lib/pi_session_files.py:34-40` · constant · ×0 files · ×0 uses

```python
SESSION_ROOTS: tuple[Path, ...]
```

<a id="interface-SESSION_SUFFIX"></a>

**`SESSION_SUFFIX`** · `src/lib/pi_session_files.py:46` · constant · ×0 files · ×0 uses

```python
SESSION_SUFFIX
```

<a id="interface-SessionFacts"></a>

**`SessionFacts`** · `src/lib/pi_session_files.py:75-85` · class · ×0 files · ×0 uses

```python
class SessionFacts
```

What a session file's entries say about the session as a whole; None where no entry says it.

`name` is Pi's last `session_info` name, `model` the last model change as `provider/id`, `thinking` the last
thinking level and `updated_at` the last entry's timestamp.

<a id="interface-SessionListing"></a>

**`SessionListing`** · `src/lib/pi_session_files.py:89-108` · class · ×0 files · ×0 uses

```python
class SessionListing
```

One session file as the import picker shows it.

`name` is Pi's last `session_info` name, `first_prompt` the start of its first user message.

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/lib/pi_session_files.py:118-120` · class · ×0 files · ×0 uses

```python
class StoredImage
```

<a id="interface-TOP_LEVEL_SESSION_DEPTH"></a>

**`TOP_LEVEL_SESSION_DEPTH`** · `src/lib/pi_session_files.py:48` · constant · ×0 files · ×0 uses

```python
TOP_LEVEL_SESSION_DEPTH
```

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/lib/pi_session_files.py:54` · constant · ×0 files · ×0 uses

```python
ThreadItem
```

<a id="interface-find_session_file"></a>

**`find_session_file`** · `src/lib/pi_session_files.py:141-152` · function · ×0 files · ×0 uses

```python
def find_session_file(session_id: str, roots: Iterable[Path] = SESSION_ROOTS) -> Path | None
```

The session file whose header carries *session_id*, searched recursively under *roots* in order.

The file name usually ends in the id, so those files are checked first; every other header is the fallback.

<a id="interface-is_archived_session_file"></a>

**`is_archived_session_file`** · `src/lib/pi_session_files.py:155-156` · function · ×0 files · ×0 uses

```python
def is_archived_session_file(path: Path) -> bool
```

<a id="interface-is_engine_file"></a>

**`is_engine_file`** · `src/lib/pi_session_files.py:159-165` · function · ×0 files · ×0 uses

```python
def is_engine_file(listing: SessionListing, roots: Iterable[Path]) -> bool
```

Whether the file is a t3 engine thread's own, not a session the user ran in a terminal.

The engine's Pi instance writes its threads flat into a root (its `--session-dir`), while terminal Pi and OMP
always nest a session under its cwd directory; an imported session's copy names its original in `importedFrom`.

<a id="interface-legacy_image_url"></a>

**`legacy_image_url`** · `src/lib/pi_session_files.py:588-589` · function · ×0 files · ×0 uses

```python
def legacy_image_url(session_id: str, entry_id: str, image_index: int) -> str
```

<a id="interface-list_sessions"></a>

**`list_sessions`** · `src/lib/pi_session_files.py:168-177` · function · ×0 files · ×0 uses

```python
def list_sessions(roots: Iterable[Path]) -> list[SessionListing]
```

Every top-level session file under *roots*, newest change first; files with no session header are left out.

Pi and OMP keep a session at `<root>/<cwd-dir>/<file>`; deeper files are subagent runs of a session
(OMP `<session-dir>/<Agent>.jsonl`, pi-subagents `.../run-0/session.jsonl`), and several share one
session id, so they are no sessions of their own.

<a id="interface-read_image"></a>

**`read_image`** · `src/lib/pi_session_files.py:360-374` · function · ×0 files · ×0 uses

```python
def read_image(path: Path, entry_id: str, image_index: int) -> StoredImage | None
```

The *image_index*-th image part of the entry *entry_id* (any branch), None when absent.

<a id="interface-read_session_facts"></a>

**`read_session_facts`** · `src/lib/pi_session_files.py:333-348` · function · ×0 files · ×0 uses

```python
def read_session_facts(path: Path) -> SessionFacts
```

The file's last name, model, thinking level and entry time, over every entry in file order.

<a id="interface-read_session_header"></a>

**`read_session_header`** · `src/lib/pi_session_files.py:123-138` · function · ×0 files · ×0 uses

```python
def read_session_header(path: Path) -> SessionHeader | None
```

The header of a Pi or OMP session file, None when the file is no session file.

<a id="interface-read_transcript"></a>

**`read_transcript`** · `src/lib/pi_session_files.py:326-330` · function · ×0 files · ×0 uses

```python
def read_transcript(path: Path, session_id: str) -> SessionTranscript
```

The items of the file's active branch, oldest first; *session_id* builds the image URLs.

<a id="interface-to_pi_format"></a>

**`to_pi_format`** · `src/lib/pi_session_files.py:274-305` · function · ×0 files · ×0 uses

```python
def to_pi_format(path: Path) -> str
```

The OMP session *path* as Pi JSONL; raises ValueError when it has no session header.

- Header: Pi's `{type, version, id, timestamp, cwd}`; OMP's `title` line goes
- `model_change` `{model: "provider/id"}` becomes `{provider, modelId}`, `title_change` a `session_info` name
- Unparsable lines are skipped
