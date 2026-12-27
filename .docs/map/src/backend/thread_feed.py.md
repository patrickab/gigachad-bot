# `src/backend/thread_feed.py`

Serves the page's agent-thread socket: live events of subscribed threads and notices that threads or decisions changed.

Each browser page holds one socket. The backend checks ownership per subscription, relays the engine's events of that thread and tells the owner's sockets when a listed thread's summary changed, so lists re-read only what changed. It also tells every socket when the open decision asks or decided entries changed, so those views need no poll.

Consumes:
- The engine's per-thread and all-threads event streams
- Postgres notifications of thread, secret, UI part, tool status and decision changes

Provides:
- `subscribed`, `event`, `resync`, `error`, `threads_changed` and per-thread change frames
- `asks_changed` and `decided_changed` frames without content, to every socket on every worker
- Long tool outputs shortened in relayed events

Invariants:
- Only one task writes to a socket
- A `subscribed` frame is sent only after the engine's event socket stands

State:
- Open sockets per user, one LISTEN per change kind and one all-threads engine stream per backend process, held while any socket is open

Facts:
- Relayed `item.added` and `item.updated` events carry the whole item, not a delta
- The `subscribed` frame carries no cursor, only whether the subscription resumed from one
- A lost LISTEN closes all sockets with 1012 once it stands again

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/lib/foundation/upstream.py`](../lib/foundation/upstream.py.md)
- [`src/lib/model_access/genai_host.py`](../lib/model_access/genai_host.py.md)
- [`src/lib/threads/decision_asks.py`](../lib/threads/decision_asks.py.md)
- [`src/lib/threads/engine.py`](../lib/threads/engine.py.md)
- [`src/lib/threads/thread_imports.py`](../lib/threads/thread_imports.py.md)
- [`src/lib/threads/thread_owners.py`](../lib/threads/thread_owners.py.md)
- [`src/lib/threads/thread_secrets.py`](../lib/threads/thread_secrets.py.md)
- [`src/lib/threads/thread_sends.py`](../lib/threads/thread_sends.py.md)
- [`src/lib/threads/thread_tool_status.py`](../lib/threads/thread_tool_status.py.md)
- [`src/lib/threads/thread_ui_parts.py`](../lib/threads/thread_ui_parts.py.md)

## Imported by

- [`src/backend/routes/threads.py`](routes/threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`THREAD_NOT_FOUND`](#interface-THREAD_NOT_FOUND) | constant | ×1 | ×2 |  | `src/backend/thread_feed.py:57` |
| [`CHANGES_LISTEN_RETRY_SECONDS`](#interface-CHANGES_LISTEN_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:62` |
| [`CURSOR_EXPIRED`](#interface-CURSOR_EXPIRED) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:58` |
| [`ClientFrame`](#interface-ClientFrame) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:174` |
| [`Frame`](#interface-Frame) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:64` |
| [`INVALID_INPUT`](#interface-INVALID_INPUT) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:59` |
| [`NoticeView`](#interface-NoticeView) | class | ×0 | ×0 |  | `src/backend/thread_feed.py:269-274` |
| [`SUMMARY_EVENT_TYPES`](#interface-SUMMARY_EVENT_TYPES) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:61` |
| [`SubscribeFrame`](#interface-SubscribeFrame) | class | ×0 | ×0 |  | `src/backend/thread_feed.py:163-166` |
| [`UnsubscribeFrame`](#interface-UnsubscribeFrame) | class | ×0 | ×0 |  | `src/backend/thread_feed.py:169-171` |
| [`announce_changed`](#interface-announce_changed) | function | ×0 | ×0 | Tell the user's sockets in this process that these threads' summaries changed. | `src/backend/thread_feed.py:394-397` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:55` |
| [`serve`](#interface-serve) | function | ×0 | ×0 | Handle the user's accepted socket until the browser leaves; a frame of no known shape closes it. | `src/backend/thread_feed.py:400-426` |

<a id="interface-THREAD_NOT_FOUND"></a>

**`THREAD_NOT_FOUND`** · `src/backend/thread_feed.py:57` · constant · ×1 files · ×2 uses

```python
THREAD_NOT_FOUND
```

<a id="interface-CHANGES_LISTEN_RETRY_SECONDS"></a>

**`CHANGES_LISTEN_RETRY_SECONDS`** · `src/backend/thread_feed.py:62` · constant · ×0 files · ×0 uses

```python
CHANGES_LISTEN_RETRY_SECONDS
```

<a id="interface-CURSOR_EXPIRED"></a>

**`CURSOR_EXPIRED`** · `src/backend/thread_feed.py:58` · constant · ×0 files · ×0 uses

```python
CURSOR_EXPIRED
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `src/backend/thread_feed.py:174` · constant · ×0 files · ×0 uses

```python
ClientFrame
```

<a id="interface-Frame"></a>

**`Frame`** · `src/backend/thread_feed.py:64` · constant · ×0 files · ×0 uses

```python
Frame
```

<a id="interface-INVALID_INPUT"></a>

**`INVALID_INPUT`** · `src/backend/thread_feed.py:59` · constant · ×0 files · ×0 uses

```python
INVALID_INPUT
```

<a id="interface-NoticeView"></a>

**`NoticeView`** · `src/backend/thread_feed.py:269-274` · class · ×0 files · ×0 uses

```python
class NoticeView(ContractModel)
```

<a id="interface-SUMMARY_EVENT_TYPES"></a>

**`SUMMARY_EVENT_TYPES`** · `src/backend/thread_feed.py:61` · constant · ×0 files · ×0 uses

```python
SUMMARY_EVENT_TYPES
```

<a id="interface-SubscribeFrame"></a>

**`SubscribeFrame`** · `src/backend/thread_feed.py:163-166` · class · ×0 files · ×0 uses

```python
class SubscribeFrame(ContractModel)
```

<a id="interface-UnsubscribeFrame"></a>

**`UnsubscribeFrame`** · `src/backend/thread_feed.py:169-171` · class · ×0 files · ×0 uses

```python
class UnsubscribeFrame(ContractModel)
```

<a id="interface-announce_changed"></a>

**`announce_changed`** · `src/backend/thread_feed.py:394-397` · function · ×0 files · ×0 uses

```python
def announce_changed(user_id: UUID, *thread_ids: str) -> None
```

Tell the user's sockets in this process that these threads' summaries changed.

<a id="interface-log"></a>

**`log`** · `src/backend/thread_feed.py:55` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-serve"></a>

**`serve`** · `src/backend/thread_feed.py:400-426` · function · ×0 files · ×0 uses

```python
async def serve(websocket: WebSocket, pool: ConnectionPool, user_id: UUID) -> None
```

Handle the user's accepted socket until the browser leaves; a frame of no known shape closes it.
