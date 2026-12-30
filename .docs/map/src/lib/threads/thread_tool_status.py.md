# `src/lib/threads/thread_tool_status.py`

Holds the status lines and passing notices that tool servers show the user in an agent thread.

Consumes:
- The `thread_tool_status` and `agent_threads` tables
- PostgreSQL `NOTIFY` to reach all backend workers

Provides:
- `ThreadToolStatus`: set, remove and read status lines, announce notices, and follow both

Facts:
- Notices are not stored: only whoever listens at that moment gets one
- A notice's text is cut to 1000 characters and further until the payload fits 7900 bytes, below the `NOTIFY` limit
- A thread no user owns is refused; a user's ownership is for the caller to check

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/storage/postgres_pool.py`](../storage/postgres_pool.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)
- [`src/lib/threads/limit_resumes.py`](limit_resumes.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadToolStatus`](#interface-ThreadToolStatus) | class | ×3 | ×7 | Status lines and notices of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_tool_status.py:50-96` |
| [`NoticeLevel`](#interface-NoticeLevel) | constant | ×2 | ×2 |  | `src/lib/threads/thread_tool_status.py:29` |
| [`ToolNotice`](#interface-ToolNotice) | class | ×2 | ×2 |  | `src/lib/threads/thread_tool_status.py:41-47` |
| [`StatusLine`](#interface-StatusLine) | class | ×1 | ×1 |  | `src/lib/threads/thread_tool_status.py:33-37` |
| [`CHANGES_CHANNEL`](#interface-CHANGES_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_tool_status.py:23` |
| [`MAX_NOTICE_PAYLOAD_BYTES`](#interface-MAX_NOTICE_PAYLOAD_BYTES) | constant | ×0 | ×0 |  | `src/lib/threads/thread_tool_status.py:27` |
| [`MAX_NOTICE_TEXT_CHARS`](#interface-MAX_NOTICE_TEXT_CHARS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_tool_status.py:25` |
| [`NOTICES_CHANNEL`](#interface-NOTICES_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_tool_status.py:24` |

<a id="interface-ThreadToolStatus"></a>

**`ThreadToolStatus`** · `src/lib/threads/thread_tool_status.py:50-96` · class · ×3 files · ×7 uses

```python
class ThreadToolStatus
```

Status lines and notices of every thread; whether the user owns the thread is for the caller to check.

<a id="interface-NoticeLevel"></a>

**`NoticeLevel`** · `src/lib/threads/thread_tool_status.py:29` · constant · ×2 files · ×2 uses

```python
NoticeLevel
```

<a id="interface-ToolNotice"></a>

**`ToolNotice`** · `src/lib/threads/thread_tool_status.py:41-47` · class · ×2 files · ×2 uses

```python
class ToolNotice
```

<a id="interface-StatusLine"></a>

**`StatusLine`** · `src/lib/threads/thread_tool_status.py:33-37` · class · ×1 files · ×1 uses

```python
class StatusLine
```

<a id="interface-CHANGES_CHANNEL"></a>

**`CHANGES_CHANNEL`** · `src/lib/threads/thread_tool_status.py:23` · constant · ×0 files · ×0 uses

```python
CHANGES_CHANNEL
```

<a id="interface-MAX_NOTICE_PAYLOAD_BYTES"></a>

**`MAX_NOTICE_PAYLOAD_BYTES`** · `src/lib/threads/thread_tool_status.py:27` · constant · ×0 files · ×0 uses

```python
MAX_NOTICE_PAYLOAD_BYTES
```

<a id="interface-MAX_NOTICE_TEXT_CHARS"></a>

**`MAX_NOTICE_TEXT_CHARS`** · `src/lib/threads/thread_tool_status.py:25` · constant · ×0 files · ×0 uses

```python
MAX_NOTICE_TEXT_CHARS
```

<a id="interface-NOTICES_CHANNEL"></a>

**`NOTICES_CHANNEL`** · `src/lib/threads/thread_tool_status.py:24` · constant · ×0 files · ×0 uses

```python
NOTICES_CHANNEL
```
