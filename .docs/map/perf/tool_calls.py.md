# `perf/tool_calls.py`

Records every tool call of every Pi session for good, so the sessions may lose their tool output later.

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/factory_records.py`](factory_records.py.md)
- [`perf/session_links.py`](session_links.py.md)
- [`src/config.py`](../src/config.py.md)
- [`src/lib/foundation/atomic_write.py`](../src/lib/foundation/atomic_write.py.md)

## Imported by

- [`perf/factory_export.py`](factory_export.py.md)
- [`perf/session_cleanup.py`](session_cleanup.py.md)
- [`skills/analyze-factory/frames.py`](../skills/analyze-factory/frames.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`read_entries`](#interface-read_entries) | function | ×2 | ×2 | Return the entries of a session file, None for another file. | `perf/tool_calls.py:217-229` |
| [`session_files`](#interface-session_files) | function | ×2 | ×2 | Return the files that may be sessions of Pi, the one unchanged for longest first. | `perf/tool_calls.py:201-214` |
| [`CLEANED_AT`](#interface-CLEANED_AT) | constant | ×1 | ×1 |  | `perf/tool_calls.py:38` |
| [`Entry`](#interface-Entry) | constant | ×1 | ×18 |  | `perf/tool_calls.py:46` |
| [`NoSessionsFolder`](#interface-NoSessionsFolder) | class | ×1 | ×1 | Pi keeps no sessions where they are expected. | `perf/tool_calls.py:126-127` |
| [`REMOVED_TEXT`](#interface-REMOVED_TEXT) | constant | ×1 | ×3 |  | `perf/tool_calls.py:37` |
| [`TOOL_CALLS`](#interface-TOOL_CALLS) | constant | ×1 | ×1 |  | `perf/tool_calls.py:49-87` |
| [`TOOL_CALL_TEXTS`](#interface-TOOL_CALL_TEXTS) | constant | ×1 | ×1 |  | `perf/tool_calls.py:88-94` |
| [`UnreadableSession`](#interface-UnreadableSession) | class | ×1 | ×1 | A session file holds a line that is no JSON, such as the last one while it is written. | `perf/tool_calls.py:130-131` |
| [`factory_role`](#interface-factory_role) | function | ×1 | ×1 | Return the role of the factory's agent that ran the session and what it worked for; None for any other session. | `perf/tool_calls.py:240-255` |
| [`load_factory_links`](#interface-load_factory_links) | function | ×1 | ×1 |  | `perf/tool_calls.py:258-259` |
| [`read_session`](#interface-read_session) | function | ×1 | ×1 | Return a row for every call whose output was not removed. | `perf/tool_calls.py:262-280` |
| [`record_tool_calls`](#interface-record_tool_calls) | function | ×1 | ×1 | Store the calls of the sessions that changed since the last recording, or of all; return the number of sessions. | `perf/tool_calls.py:290-332` |
| [`store_calls`](#interface-store_calls) | function | ×1 | ×2 | Store the rows, each replacing the stored one of its call; with `is_only_missing` stored ones stay. | `perf/tool_calls.py:342-351` |
| [`unprocessed`](#interface-unprocessed) | function | ×1 | ×1 | Name the session a failure belongs to. | `perf/tool_calls.py:335-339` |
| [`CHARACTERS_PER_TOKEN`](#interface-CHARACTERS_PER_TOKEN) | constant | ×0 | ×0 |  | `perf/tool_calls.py:39` |
| [`IMAGE_TOKENS`](#interface-IMAGE_TOKENS) | constant | ×0 | ×0 |  | `perf/tool_calls.py:40` |
| [`LAST_RECORDING_FILE`](#interface-LAST_RECORDING_FILE) | constant | ×0 | ×0 |  | `perf/tool_calls.py:43` |
| [`MAX_TEXT_CHARACTERS`](#interface-MAX_TEXT_CHARACTERS) | constant | ×0 | ×0 |  | `perf/tool_calls.py:41` |
| [`ROWS_PER_WRITE`](#interface-ROWS_PER_WRITE) | constant | ×0 | ×0 |  | `perf/tool_calls.py:42` |
| [`ReadSession`](#interface-ReadSession) | class | ×0 | ×0 | The rows of one session. | `perf/tool_calls.py:147-152` |
| [`Row`](#interface-Row) | constant | ×0 | ×0 |  | `perf/tool_calls.py:47` |
| [`SessionCalls`](#interface-SessionCalls) | class | ×0 | ×0 | Rows ready for `store_calls`. | `perf/tool_calls.py:135-143` |
| [`USER_ROLE`](#interface-USER_ROLE) | constant | ×0 | ×0 |  | `perf/tool_calls.py:44` |

<a id="interface-read_entries"></a>

**`read_entries`** · `perf/tool_calls.py:217-229` · function · ×2 files · ×2 uses

```python
def read_entries(path: Path) -> list[Entry] | None
```

Return the entries of a session file, None for another file.

Raises UnreadableSession for a session with a line that is no JSON.

<a id="interface-session_files"></a>

**`session_files`** · `perf/tool_calls.py:201-214` · function · ×2 files · ×2 uses

```python
def session_files() -> list[Path]
```

Return the files that may be sessions of Pi, the one unchanged for longest first.

Raises NoSessionsFolder rather than passing for a user without sessions.

<a id="interface-CLEANED_AT"></a>

**`CLEANED_AT`** · `perf/tool_calls.py:38` · constant · ×1 files · ×1 uses

```python
CLEANED_AT
```

<a id="interface-Entry"></a>

**`Entry`** · `perf/tool_calls.py:46` · constant · ×1 files · ×18 uses

```python
Entry
```

<a id="interface-NoSessionsFolder"></a>

**`NoSessionsFolder`** · `perf/tool_calls.py:126-127` · class · ×1 files · ×1 uses

```python
class NoSessionsFolder(Exception)
```

Pi keeps no sessions where they are expected.

<a id="interface-REMOVED_TEXT"></a>

**`REMOVED_TEXT`** · `perf/tool_calls.py:37` · constant · ×1 files · ×3 uses

```python
REMOVED_TEXT
```

<a id="interface-TOOL_CALLS"></a>

**`TOOL_CALLS`** · `perf/tool_calls.py:49-87` · constant · ×1 files · ×1 uses

```python
TOOL_CALLS
```

<a id="interface-TOOL_CALL_TEXTS"></a>

**`TOOL_CALL_TEXTS`** · `perf/tool_calls.py:88-94` · constant · ×1 files · ×1 uses

```python
TOOL_CALL_TEXTS
```

<a id="interface-UnreadableSession"></a>

**`UnreadableSession`** · `perf/tool_calls.py:130-131` · class · ×1 files · ×1 uses

```python
class UnreadableSession(Exception)
```

A session file holds a line that is no JSON, such as the last one while it is written.

<a id="interface-factory_role"></a>

**`factory_role`** · `perf/tool_calls.py:240-255` · function · ×1 files · ×1 uses

```python
def factory_role(path: Path, entries: Iterable[Entry]) -> tuple[str, str | None] | None
```

Return the role of the factory's agent that ran the session and what it worked for; None for any other session.

<a id="interface-load_factory_links"></a>

**`load_factory_links`** · `perf/tool_calls.py:258-259` · function · ×1 files · ×1 uses

```python
def load_factory_links() -> FactoryLinks
```

<a id="interface-read_session"></a>

**`read_session`** · `perf/tool_calls.py:262-280` · function · ×1 files · ×1 uses

```python
def read_session(path: Path, entries: list[Entry], factory_links: FactoryLinks) -> ReadSession
```

Return a row for every call whose output was not removed.

A session with branches is read in the order of its file: a result then counts for requests of other branches too.

<a id="interface-record_tool_calls"></a>

**`record_tool_calls`** · `perf/tool_calls.py:290-332` · function · ×1 files · ×1 uses

```python
def record_tool_calls(is_full: bool) -> int
```

Store the calls of the sessions that changed since the last recording, or of all; return the number of sessions.

Raises an ExceptionGroup of the sessions that could not be read, once every other one is stored. Only a full
recording or a change of the session reads such a one again.

<a id="interface-store_calls"></a>

**`store_calls`** · `perf/tool_calls.py:342-351` · function · ×1 files · ×2 uses

```python
def store_calls(calls: SessionCalls, is_only_missing: bool = False) -> None
```

Store the rows, each replacing the stored one of its call; with `is_only_missing` stored ones stay.

<a id="interface-unprocessed"></a>

**`unprocessed`** · `perf/tool_calls.py:335-339` · function · ×1 files · ×1 uses

```python
def unprocessed(path: Path, cause: Exception) -> Exception
```

Name the session a failure belongs to.

<a id="interface-CHARACTERS_PER_TOKEN"></a>

**`CHARACTERS_PER_TOKEN`** · `perf/tool_calls.py:39` · constant · ×0 files · ×0 uses

```python
CHARACTERS_PER_TOKEN
```

<a id="interface-IMAGE_TOKENS"></a>

**`IMAGE_TOKENS`** · `perf/tool_calls.py:40` · constant · ×0 files · ×0 uses

```python
IMAGE_TOKENS
```

<a id="interface-LAST_RECORDING_FILE"></a>

**`LAST_RECORDING_FILE`** · `perf/tool_calls.py:43` · constant · ×0 files · ×0 uses

```python
LAST_RECORDING_FILE
```

<a id="interface-MAX_TEXT_CHARACTERS"></a>

**`MAX_TEXT_CHARACTERS`** · `perf/tool_calls.py:41` · constant · ×0 files · ×0 uses

```python
MAX_TEXT_CHARACTERS
```

<a id="interface-ROWS_PER_WRITE"></a>

**`ROWS_PER_WRITE`** · `perf/tool_calls.py:42` · constant · ×0 files · ×0 uses

```python
ROWS_PER_WRITE
```

<a id="interface-ReadSession"></a>

**`ReadSession`** · `perf/tool_calls.py:147-152` · class · ×0 files · ×0 uses

```python
class ReadSession
```

The rows of one session.

<a id="interface-Row"></a>

**`Row`** · `perf/tool_calls.py:47` · constant · ×0 files · ×0 uses

```python
Row
```

<a id="interface-SessionCalls"></a>

**`SessionCalls`** · `perf/tool_calls.py:135-143` · class · ×0 files · ×0 uses

```python
class SessionCalls
```

Rows ready for `store_calls`.

<a id="interface-USER_ROLE"></a>

**`USER_ROLE`** · `perf/tool_calls.py:44` · constant · ×0 files · ×0 uses

```python
USER_ROLE
```
