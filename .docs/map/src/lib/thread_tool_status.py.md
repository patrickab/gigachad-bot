# `src/lib/thread_tool_status.py`

Keeps the status lines that agents' tool servers show in a thread and passes on their one-time notices.

A tool server (a process that gives an agent extra tools) can show a short line of what it is doing, or raise a notice for the user. genai-host, the service that runs the agents, posts both to the backend; this module stores the lines and spreads both to every backend worker, whose sockets reach the browsers.

Consumes:
- Table `thread_tool_status`, and `agent_threads` to check that the thread exists
- Postgres NOTIFY and LISTEN, as production runs several backend workers

Provides:
- The latest text per thread, server and key
- Streams of threads whose lines changed and of notices, from any worker

Invariants:
- One line per thread, server and key; a null text removes it
- Notices are never stored: a browser not connected at that moment does not get them
- This module is the only reader and writer of `thread_tool_status`

State:
- Status lines in PostgreSQL
- Channels `thread_tool_status` (payload the thread id) and `thread_tool_notices` (payload the notice as JSON)

Facts:
- NOTIFY payloads are limited to 8000 bytes: a notice's text is cut to 1000 characters, then halved until the JSON fits 7900 bytes
- A notice too large even without its text, for example through its action, raises `ValueError`
- Callers check thread ownership themselves; the module only refuses a thread nobody registered

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/postgres_pool.py`](postgres_pool.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/thread_feed.py`](../backend/thread_feed.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NoticeLevel`](#interface-NoticeLevel) | constant | ×2 | ×2 |  | `src/lib/thread_tool_status.py:38` |
| [`ThreadToolStatus`](#interface-ThreadToolStatus) | class | ×2 | ×5 | Every thread's tool-server status lines and notices; callers check thread ownership themselves. | `src/lib/thread_tool_status.py:61-110` |
| [`ToolNotice`](#interface-ToolNotice) | class | ×2 | ×2 | A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`. | `src/lib/thread_tool_status.py:50-58` |
| [`StatusLine`](#interface-StatusLine) | class | ×1 | ×1 |  | `src/lib/thread_tool_status.py:42-46` |
| [`CHANGES_CHANNEL`](#interface-CHANGES_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/thread_tool_status.py:33` |
| [`MAX_NOTICE_PAYLOAD_BYTES`](#interface-MAX_NOTICE_PAYLOAD_BYTES) | constant | ×0 | ×0 |  | `src/lib/thread_tool_status.py:36` |
| [`MAX_NOTICE_TEXT_CHARS`](#interface-MAX_NOTICE_TEXT_CHARS) | constant | ×0 | ×0 |  | `src/lib/thread_tool_status.py:35` |
| [`NOTICES_CHANNEL`](#interface-NOTICES_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/thread_tool_status.py:34` |

<a id="interface-NoticeLevel"></a>

**`NoticeLevel`** · `src/lib/thread_tool_status.py:38` · constant · ×2 files · ×2 uses

```python
NoticeLevel
```

<a id="interface-ThreadToolStatus"></a>

**`ThreadToolStatus`** · `src/lib/thread_tool_status.py:61-110` · class · ×2 files · ×5 uses

```python
class ThreadToolStatus
```

Every thread's tool-server status lines and notices; callers check thread ownership themselves.

<a id="interface-ToolNotice"></a>

**`ToolNotice`** · `src/lib/thread_tool_status.py:50-58` · class · ×2 files · ×2 uses

```python
class ToolNotice
```

A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`.

<a id="interface-StatusLine"></a>

**`StatusLine`** · `src/lib/thread_tool_status.py:42-46` · class · ×1 files · ×1 uses

```python
class StatusLine
```

<a id="interface-CHANGES_CHANNEL"></a>

**`CHANGES_CHANNEL`** · `src/lib/thread_tool_status.py:33` · constant · ×0 files · ×0 uses

```python
CHANGES_CHANNEL
```

<a id="interface-MAX_NOTICE_PAYLOAD_BYTES"></a>

**`MAX_NOTICE_PAYLOAD_BYTES`** · `src/lib/thread_tool_status.py:36` · constant · ×0 files · ×0 uses

```python
MAX_NOTICE_PAYLOAD_BYTES
```

<a id="interface-MAX_NOTICE_TEXT_CHARS"></a>

**`MAX_NOTICE_TEXT_CHARS`** · `src/lib/thread_tool_status.py:35` · constant · ×0 files · ×0 uses

```python
MAX_NOTICE_TEXT_CHARS
```

<a id="interface-NOTICES_CHANNEL"></a>

**`NOTICES_CHANNEL`** · `src/lib/thread_tool_status.py:34` · constant · ×0 files · ×0 uses

```python
NOTICES_CHANNEL
```
