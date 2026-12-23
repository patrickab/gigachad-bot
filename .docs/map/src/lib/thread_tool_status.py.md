# `src/lib/thread_tool_status.py`

Stores tool-server status lines of threads and relays their notices live over Postgres NOTIFY, never storing notices.

Status lines are rows (latest per thread, server, key) and survive reloads; a notice is only a NOTIFY on `thread_tool_notices` that every worker relays to sockets subscribed to the thread as `tool_notice`.

Consumes:
- Postgres pool (tables thread_tool_status, agent_threads)

Provides:
- ThreadToolStatus.set_line/lines/announce_notice/changes/notices
- ToolNotice (thread_id, notice_id, level, text, action, at), NoticeLevel info|warning|error, StatusLine

Invariants:
- Notices are never stored: a browser not subscribed at that moment never sees one, a reload shows none
- Notice text is cut to 1000 chars and the payload to 7900 bytes
- ThreadNotOwned for a thread without an `agent_threads` row

Facts:
- Callable from backend code directly (no pi-host needed); the only current caller is `backend.routes.tool_server.post_thread_item`

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NoticeLevel`](#interface-NoticeLevel) | constant | ×2 | ×2 |  | `src/lib/thread_tool_status.py:37` |
| [`ToolNotice`](#interface-ToolNotice) | class | ×2 | ×2 | A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`. | `src/lib/thread_tool_status.py:49-57` |
| [`StatusLine`](#interface-StatusLine) | class | ×1 | ×1 |  | `src/lib/thread_tool_status.py:41-45` |
| [`ThreadToolStatus`](#interface-ThreadToolStatus) | class | ×1 | ×3 | Every thread's tool-server status lines and notices; callers check thread ownership themselves. | `src/lib/thread_tool_status.py:60-109` |
| [`CHANGES_CHANNEL`](#interface-CHANGES_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/thread_tool_status.py:32` |
| [`MAX_NOTICE_PAYLOAD_BYTES`](#interface-MAX_NOTICE_PAYLOAD_BYTES) | constant | ×0 | ×0 |  | `src/lib/thread_tool_status.py:35` |
| [`MAX_NOTICE_TEXT_CHARS`](#interface-MAX_NOTICE_TEXT_CHARS) | constant | ×0 | ×0 |  | `src/lib/thread_tool_status.py:34` |
| [`NOTICES_CHANNEL`](#interface-NOTICES_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/thread_tool_status.py:33` |

<a id="interface-NoticeLevel"></a>

**`NoticeLevel`** · `src/lib/thread_tool_status.py:37` · constant · ×2 files · ×2 uses

```python
NoticeLevel
```

<a id="interface-ToolNotice"></a>

**`ToolNotice`** · `src/lib/thread_tool_status.py:49-57` · class · ×2 files · ×2 uses

```python
class ToolNotice
```

A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`.

<a id="interface-StatusLine"></a>

**`StatusLine`** · `src/lib/thread_tool_status.py:41-45` · class · ×1 files · ×1 uses

```python
class StatusLine
```

<a id="interface-ThreadToolStatus"></a>

**`ThreadToolStatus`** · `src/lib/thread_tool_status.py:60-109` · class · ×1 files · ×3 uses

```python
class ThreadToolStatus
```

Every thread's tool-server status lines and notices; callers check thread ownership themselves.

<a id="interface-CHANGES_CHANNEL"></a>

**`CHANGES_CHANNEL`** · `src/lib/thread_tool_status.py:32` · constant · ×0 files · ×0 uses

```python
CHANGES_CHANNEL
```

<a id="interface-MAX_NOTICE_PAYLOAD_BYTES"></a>

**`MAX_NOTICE_PAYLOAD_BYTES`** · `src/lib/thread_tool_status.py:35` · constant · ×0 files · ×0 uses

```python
MAX_NOTICE_PAYLOAD_BYTES
```

<a id="interface-MAX_NOTICE_TEXT_CHARS"></a>

**`MAX_NOTICE_TEXT_CHARS`** · `src/lib/thread_tool_status.py:34` · constant · ×0 files · ×0 uses

```python
MAX_NOTICE_TEXT_CHARS
```

<a id="interface-NOTICES_CHANNEL"></a>

**`NOTICES_CHANNEL`** · `src/lib/thread_tool_status.py:33` · constant · ×0 files · ×0 uses

```python
NOTICES_CHANNEL
```
