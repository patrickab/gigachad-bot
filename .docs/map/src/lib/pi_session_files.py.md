# `src/lib/pi_session_files.py`

Read-only transcripts of Pi and OMP session files that are not threads (contract legacy-session-transcript).

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionHeader`](#interface-SessionHeader) | class | ×1 | ×1 | A session file's header line; `title` only where OMP stores one. | `src/lib/pi_session_files.py:57-64` |
| [`SessionSource`](#interface-SessionSource) | constant | ×1 | ×2 |  | `src/lib/pi_session_files.py:53` |
| [`SessionTranscript`](#interface-SessionTranscript) | class | ×1 | ×2 |  | `src/lib/pi_session_files.py:101-103` |
| [`ARCHIVE_DIRECTORY_NAME`](#interface-ARCHIVE_DIRECTORY_NAME) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:43` |
| [`INTERACTIVE_SESSION_ROOTS`](#interface-INTERACTIVE_SESSION_ROOTS) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:42` |
| [`SESSION_ROOTS`](#interface-SESSION_ROOTS) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:34-40` |
| [`SESSION_SUFFIX`](#interface-SESSION_SUFFIX) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:46` |
| [`SessionFacts`](#interface-SessionFacts) | class | ×0 | ×0 | What a session file's entries say about the session as a whole; None where no entry says it. | `src/lib/pi_session_files.py:68-78` |
| [`SessionListing`](#interface-SessionListing) | class | ×0 | ×0 | One session file as the import picker shows it; `name` is Pi's last `session_info` name. | `src/lib/pi_session_files.py:82-97` |
| [`StoredImage`](#interface-StoredImage) | class | ×0 | ×0 |  | `src/lib/pi_session_files.py:107-109` |
| [`ThreadItem`](#interface-ThreadItem) | constant | ×0 | ×0 |  | `src/lib/pi_session_files.py:52` |
| [`find_session_file`](#interface-find_session_file) | function | ×0 | ×0 | The session file whose header carries *session_id*, searched recursively under *roots* in order. | `src/lib/pi_session_files.py:130-141` |
| [`is_archived_session_file`](#interface-is_archived_session_file) | function | ×0 | ×0 |  | `src/lib/pi_session_files.py:144-145` |
| [`legacy_image_url`](#interface-legacy_image_url) | function | ×0 | ×0 |  | `src/lib/pi_session_files.py:523-524` |
| [`list_sessions`](#interface-list_sessions) | function | ×0 | ×0 | Every session file under *roots*, newest change first; files with no session header are left out. | `src/lib/pi_session_files.py:148-151` |
| [`read_image`](#interface-read_image) | function | ×0 | ×0 | The *image_index*-th image part of the entry *entry_id* (any branch), None when absent. | `src/lib/pi_session_files.py:301-315` |
| [`read_session_facts`](#interface-read_session_facts) | function | ×0 | ×0 | The file's last name, model, thinking level and entry time, over every entry in file order. | `src/lib/pi_session_files.py:274-289` |
| [`read_session_header`](#interface-read_session_header) | function | ×0 | ×0 | The header of a Pi or OMP session file, None when the file is no session file. | `src/lib/pi_session_files.py:112-127` |
| [`read_transcript`](#interface-read_transcript) | function | ×0 | ×0 | The items of the file's active branch, oldest first; *session_id* builds the image URLs. | `src/lib/pi_session_files.py:267-271` |
| [`to_pi_format`](#interface-to_pi_format) | function | ×0 | ×0 | The OMP session *path* as Pi JSONL; raises ValueError when it has no session header. | `src/lib/pi_session_files.py:215-246` |

<a id="interface-SessionHeader"></a>

**`SessionHeader`** · `src/lib/pi_session_files.py:57-64` · class · ×1 files · ×1 uses

```python
class SessionHeader
```

A session file's header line; `title` only where OMP stores one.

<a id="interface-SessionSource"></a>

**`SessionSource`** · `src/lib/pi_session_files.py:53` · constant · ×1 files · ×2 uses

```python
SessionSource
```

<a id="interface-SessionTranscript"></a>

**`SessionTranscript`** · `src/lib/pi_session_files.py:101-103` · class · ×1 files · ×2 uses

```python
class SessionTranscript
```

<a id="interface-ARCHIVE_DIRECTORY_NAME"></a>

**`ARCHIVE_DIRECTORY_NAME`** · `src/lib/pi_session_files.py:43` · constant · ×0 files · ×0 uses

```python
ARCHIVE_DIRECTORY_NAME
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

**`SessionFacts`** · `src/lib/pi_session_files.py:68-78` · class · ×0 files · ×0 uses

```python
class SessionFacts
```

What a session file's entries say about the session as a whole; None where no entry says it.

`name` is Pi's last `session_info` name, `model` the last model change as `provider/id`, `thinking` the last
thinking level and `updated_at` the last entry's timestamp.

<a id="interface-SessionListing"></a>

**`SessionListing`** · `src/lib/pi_session_files.py:82-97` · class · ×0 files · ×0 uses

```python
class SessionListing
```

One session file as the import picker shows it; `name` is Pi's last `session_info` name.

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/lib/pi_session_files.py:107-109` · class · ×0 files · ×0 uses

```python
class StoredImage
```

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/lib/pi_session_files.py:52` · constant · ×0 files · ×0 uses

```python
ThreadItem
```

<a id="interface-find_session_file"></a>

**`find_session_file`** · `src/lib/pi_session_files.py:130-141` · function · ×0 files · ×0 uses

```python
def find_session_file(session_id: str, roots: Iterable[Path] = SESSION_ROOTS) -> Path | None
```

The session file whose header carries *session_id*, searched recursively under *roots* in order.

The file name usually ends in the id, so those files are checked first; every other header is the fallback.

<a id="interface-is_archived_session_file"></a>

**`is_archived_session_file`** · `src/lib/pi_session_files.py:144-145` · function · ×0 files · ×0 uses

```python
def is_archived_session_file(path: Path) -> bool
```

<a id="interface-legacy_image_url"></a>

**`legacy_image_url`** · `src/lib/pi_session_files.py:523-524` · function · ×0 files · ×0 uses

```python
def legacy_image_url(session_id: str, entry_id: str, image_index: int) -> str
```

<a id="interface-list_sessions"></a>

**`list_sessions`** · `src/lib/pi_session_files.py:148-151` · function · ×0 files · ×0 uses

```python
def list_sessions(roots: Iterable[Path]) -> list[SessionListing]
```

Every session file under *roots*, newest change first; files with no session header are left out.

<a id="interface-read_image"></a>

**`read_image`** · `src/lib/pi_session_files.py:301-315` · function · ×0 files · ×0 uses

```python
def read_image(path: Path, entry_id: str, image_index: int) -> StoredImage | None
```

The *image_index*-th image part of the entry *entry_id* (any branch), None when absent.

<a id="interface-read_session_facts"></a>

**`read_session_facts`** · `src/lib/pi_session_files.py:274-289` · function · ×0 files · ×0 uses

```python
def read_session_facts(path: Path) -> SessionFacts
```

The file's last name, model, thinking level and entry time, over every entry in file order.

<a id="interface-read_session_header"></a>

**`read_session_header`** · `src/lib/pi_session_files.py:112-127` · function · ×0 files · ×0 uses

```python
def read_session_header(path: Path) -> SessionHeader | None
```

The header of a Pi or OMP session file, None when the file is no session file.

<a id="interface-read_transcript"></a>

**`read_transcript`** · `src/lib/pi_session_files.py:267-271` · function · ×0 files · ×0 uses

```python
def read_transcript(path: Path, session_id: str) -> SessionTranscript
```

The items of the file's active branch, oldest first; *session_id* builds the image URLs.

<a id="interface-to_pi_format"></a>

**`to_pi_format`** · `src/lib/pi_session_files.py:215-246` · function · ×0 files · ×0 uses

```python
def to_pi_format(path: Path) -> str
```

The OMP session *path* as Pi JSONL; raises ValueError when it has no session header.

- Header: Pi's `{type, version, id, timestamp, cwd}`; OMP's `title` line goes
- `model_change` `{model: "provider/id"}` becomes `{provider, modelId}`, `title_change` a `session_info` name
- Unparsable lines are skipped
