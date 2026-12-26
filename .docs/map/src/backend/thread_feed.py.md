# `src/backend/thread_feed.py`

The hub behind the page's agent-thread WebSocket (contract threads-http-api): what reaches the open sockets of this…

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/lib/engine.py`](../lib/engine.py.md)
- [`src/lib/genai_host.py`](../lib/genai_host.py.md)
- [`src/lib/thread_imports.py`](../lib/thread_imports.py.md)
- [`src/lib/thread_owners.py`](../lib/thread_owners.py.md)
- [`src/lib/thread_secrets.py`](../lib/thread_secrets.py.md)
- [`src/lib/thread_sends.py`](../lib/thread_sends.py.md)
- [`src/lib/thread_tool_status.py`](../lib/thread_tool_status.py.md)
- [`src/lib/thread_ui_parts.py`](../lib/thread_ui_parts.py.md)
- [`src/lib/upstream.py`](../lib/upstream.py.md)

## Imported by

- [`src/backend/routes/threads.py`](routes/threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`THREAD_NOT_FOUND`](#interface-THREAD_NOT_FOUND) | constant | ×1 | ×2 |  | `src/backend/thread_feed.py:52` |
| [`CHANGES_LISTEN_RETRY_SECONDS`](#interface-CHANGES_LISTEN_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:57` |
| [`CURSOR_EXPIRED`](#interface-CURSOR_EXPIRED) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:53` |
| [`ClientFrame`](#interface-ClientFrame) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:166` |
| [`Frame`](#interface-Frame) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:59` |
| [`INVALID_INPUT`](#interface-INVALID_INPUT) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:54` |
| [`NoticeView`](#interface-NoticeView) | class | ×0 | ×0 |  | `src/backend/thread_feed.py:256-261` |
| [`SUMMARY_EVENT_TYPES`](#interface-SUMMARY_EVENT_TYPES) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:56` |
| [`SubscribeFrame`](#interface-SubscribeFrame) | class | ×0 | ×0 |  | `src/backend/thread_feed.py:155-158` |
| [`UnsubscribeFrame`](#interface-UnsubscribeFrame) | class | ×0 | ×0 |  | `src/backend/thread_feed.py:161-163` |
| [`announce_changed`](#interface-announce_changed) | function | ×0 | ×0 | Tell the user's sockets in this process that these threads' summaries changed. | `src/backend/thread_feed.py:376-379` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:50` |
| [`serve`](#interface-serve) | function | ×0 | ×0 | Handle the user's accepted socket until the browser leaves; a frame of no known shape closes it. | `src/backend/thread_feed.py:382-408` |

<a id="interface-THREAD_NOT_FOUND"></a>

**`THREAD_NOT_FOUND`** · `src/backend/thread_feed.py:52` · constant · ×1 files · ×2 uses

```python
THREAD_NOT_FOUND
```

<a id="interface-CHANGES_LISTEN_RETRY_SECONDS"></a>

**`CHANGES_LISTEN_RETRY_SECONDS`** · `src/backend/thread_feed.py:57` · constant · ×0 files · ×0 uses

```python
CHANGES_LISTEN_RETRY_SECONDS
```

<a id="interface-CURSOR_EXPIRED"></a>

**`CURSOR_EXPIRED`** · `src/backend/thread_feed.py:53` · constant · ×0 files · ×0 uses

```python
CURSOR_EXPIRED
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `src/backend/thread_feed.py:166` · constant · ×0 files · ×0 uses

```python
ClientFrame
```

<a id="interface-Frame"></a>

**`Frame`** · `src/backend/thread_feed.py:59` · constant · ×0 files · ×0 uses

```python
Frame
```

<a id="interface-INVALID_INPUT"></a>

**`INVALID_INPUT`** · `src/backend/thread_feed.py:54` · constant · ×0 files · ×0 uses

```python
INVALID_INPUT
```

<a id="interface-NoticeView"></a>

**`NoticeView`** · `src/backend/thread_feed.py:256-261` · class · ×0 files · ×0 uses

```python
class NoticeView(ContractModel)
```

<a id="interface-SUMMARY_EVENT_TYPES"></a>

**`SUMMARY_EVENT_TYPES`** · `src/backend/thread_feed.py:56` · constant · ×0 files · ×0 uses

```python
SUMMARY_EVENT_TYPES
```

<a id="interface-SubscribeFrame"></a>

**`SubscribeFrame`** · `src/backend/thread_feed.py:155-158` · class · ×0 files · ×0 uses

```python
class SubscribeFrame(ContractModel)
```

<a id="interface-UnsubscribeFrame"></a>

**`UnsubscribeFrame`** · `src/backend/thread_feed.py:161-163` · class · ×0 files · ×0 uses

```python
class UnsubscribeFrame(ContractModel)
```

<a id="interface-announce_changed"></a>

**`announce_changed`** · `src/backend/thread_feed.py:376-379` · function · ×0 files · ×0 uses

```python
def announce_changed(user_id: UUID, *thread_ids: str) -> None
```

Tell the user's sockets in this process that these threads' summaries changed.

<a id="interface-log"></a>

**`log`** · `src/backend/thread_feed.py:50` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-serve"></a>

**`serve`** · `src/backend/thread_feed.py:382-408` · function · ×0 files · ×0 uses

```python
async def serve(websocket: WebSocket, pool: ConnectionPool, user_id: UUID) -> None
```

Handle the user's accepted socket until the browser leaves; a frame of no known shape closes it.
