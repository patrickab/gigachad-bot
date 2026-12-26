# `src/lib/threads/thread_tool_status.py`

Tool-server status lines and notices of agent threads (contract thread-features-seams, "Backend HTTP").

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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NoticeLevel`](#interface-NoticeLevel) | constant | ×2 | ×2 |  | `src/lib/threads/thread_tool_status.py:38` |
| [`ThreadToolStatus`](#interface-ThreadToolStatus) | class | ×2 | ×5 | Every thread's tool-server status lines and notices; callers check thread ownership themselves. | `src/lib/threads/thread_tool_status.py:61-110` |
| [`ToolNotice`](#interface-ToolNotice) | class | ×2 | ×2 | A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`. | `src/lib/threads/thread_tool_status.py:50-58` |
| [`StatusLine`](#interface-StatusLine) | class | ×1 | ×1 |  | `src/lib/threads/thread_tool_status.py:42-46` |
| [`CHANGES_CHANNEL`](#interface-CHANGES_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_tool_status.py:33` |
| [`MAX_NOTICE_PAYLOAD_BYTES`](#interface-MAX_NOTICE_PAYLOAD_BYTES) | constant | ×0 | ×0 |  | `src/lib/threads/thread_tool_status.py:36` |
| [`MAX_NOTICE_TEXT_CHARS`](#interface-MAX_NOTICE_TEXT_CHARS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_tool_status.py:35` |
| [`NOTICES_CHANNEL`](#interface-NOTICES_CHANNEL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_tool_status.py:34` |

<a id="interface-NoticeLevel"></a>

**`NoticeLevel`** · `src/lib/threads/thread_tool_status.py:38` · constant · ×2 files · ×2 uses

```python
NoticeLevel
```

<a id="interface-ThreadToolStatus"></a>

**`ThreadToolStatus`** · `src/lib/threads/thread_tool_status.py:61-110` · class · ×2 files · ×5 uses

```python
class ThreadToolStatus
```

Every thread's tool-server status lines and notices; callers check thread ownership themselves.

<a id="interface-ToolNotice"></a>

**`ToolNotice`** · `src/lib/threads/thread_tool_status.py:50-58` · class · ×2 files · ×2 uses

```python
class ToolNotice
```

A notice of a thread's tool server; `notice_id` is unique per notice, `action` harness-bridge's `NoticeAction`.

<a id="interface-StatusLine"></a>

**`StatusLine`** · `src/lib/threads/thread_tool_status.py:42-46` · class · ×1 files · ×1 uses

```python
class StatusLine
```

<a id="interface-CHANGES_CHANNEL"></a>

**`CHANGES_CHANNEL`** · `src/lib/threads/thread_tool_status.py:33` · constant · ×0 files · ×0 uses

```python
CHANGES_CHANNEL
```

<a id="interface-MAX_NOTICE_PAYLOAD_BYTES"></a>

**`MAX_NOTICE_PAYLOAD_BYTES`** · `src/lib/threads/thread_tool_status.py:36` · constant · ×0 files · ×0 uses

```python
MAX_NOTICE_PAYLOAD_BYTES
```

<a id="interface-MAX_NOTICE_TEXT_CHARS"></a>

**`MAX_NOTICE_TEXT_CHARS`** · `src/lib/threads/thread_tool_status.py:35` · constant · ×0 files · ×0 uses

```python
MAX_NOTICE_TEXT_CHARS
```

<a id="interface-NOTICES_CHANNEL"></a>

**`NOTICES_CHANNEL`** · `src/lib/threads/thread_tool_status.py:34` · constant · ×0 files · ×0 uses

```python
NOTICES_CHANNEL
```
