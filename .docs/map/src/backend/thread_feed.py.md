# `src/backend/thread_feed.py`

Serves the page's agent-thread socket: live events of subscribed threads and notices that something changed.

Each page holds one socket. The backend checks ownership per subscription, relays the engine's events of that thread and tells the owner's sockets when a listed thread's summary changed, so lists re-read only what changed. It also tells every socket when the decided entries changed, so that view needs no poll.

Consumes:
- The engine's per-thread and all-threads event streams
- The engine client's shortening of long tool outputs in a thread's events
- Postgres notifications of thread, secret, UI part, tool status, tool notice and decision changes

Provides:
- `subscribed`, `event`, `resync`, `error`, `threads_changed`, per-thread change and `tool_notice` frames
- A `decided_changed` frame without content, to every socket on every worker
- A regular `ping` frame as heartbeat
- Waiting messages shown as typed in relayed events
- A close with 1012 when a change may have been missed, so the browser reconnects and reads again

Invariants:
- Every frame but the heartbeat goes through the socket's one outbox and writer task, so these keep their order
- For an engine thread, `subscribed` is sent only after its event stream stands; a read-only import gets it at once and no events

State:
- Open sockets per user, in this process only
- One listener per change kind and one all-threads engine stream per backend process, held while any socket is open

Facts:
- Relayed `item.added` and `item.updated` events carry the whole item, not a delta
- The `subscribed` frame carries no cursor, only whether the subscription resumed from one
- A refused resume cursor becomes a `resync` frame
- A thread's stream that ends without a failure posts an `error` frame unless the thread was deleted
- After a gap the engine cannot replay, every listed thread of connected users is announced
- A socket's outbox has no bound: a slow browser's frames pile up in memory
- A client frame of unknown shape closes the socket

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/http_plumbing.py`](http_plumbing.py.md)
- [`src/backend/sync.py`](sync.py.md)
- [`src/lib/foundation/background.py`](../lib/foundation/background.py.md)
- [`src/lib/foundation/upstream.py`](../lib/foundation/upstream.py.md)
- [`src/lib/threads/decisions.py`](../lib/threads/decisions.py.md)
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
| [`THREAD_NOT_FOUND`](#interface-THREAD_NOT_FOUND) | constant | ×1 | ×2 |  | `src/backend/thread_feed.py:35` |
| [`CURSOR_EXPIRED`](#interface-CURSOR_EXPIRED) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:36` |
| [`ClientFrame`](#interface-ClientFrame) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:144` |
| [`Frame`](#interface-Frame) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:41` |
| [`INVALID_INPUT`](#interface-INVALID_INPUT) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:37` |
| [`NoticeView`](#interface-NoticeView) | class | ×0 | ×0 |  | `src/backend/thread_feed.py:201-206` |
| [`SUMMARY_EVENT_TYPES`](#interface-SUMMARY_EVENT_TYPES) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:39` |
| [`SubscribeFrame`](#interface-SubscribeFrame) | class | ×0 | ×0 |  | `src/backend/thread_feed.py:133-136` |
| [`UnsubscribeFrame`](#interface-UnsubscribeFrame) | class | ×0 | ×0 |  | `src/backend/thread_feed.py:139-141` |
| [`announce_changed`](#interface-announce_changed) | function | ×0 | ×0 | Tell the user's sockets in this process that these threads' summaries changed. | `src/backend/thread_feed.py:306-309` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/thread_feed.py:31` |
| [`serve`](#interface-serve) | function | ×0 | ×0 | Handle the user's accepted socket until the browser leaves; a frame of no known shape closes it. | `src/backend/thread_feed.py:312-339` |

<a id="interface-THREAD_NOT_FOUND"></a>

**`THREAD_NOT_FOUND`** · `src/backend/thread_feed.py:35` · constant · ×1 files · ×2 uses

```python
THREAD_NOT_FOUND
```

<a id="interface-CURSOR_EXPIRED"></a>

**`CURSOR_EXPIRED`** · `src/backend/thread_feed.py:36` · constant · ×0 files · ×0 uses

```python
CURSOR_EXPIRED
```

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `src/backend/thread_feed.py:144` · constant · ×0 files · ×0 uses

```python
ClientFrame
```

<a id="interface-Frame"></a>

**`Frame`** · `src/backend/thread_feed.py:41` · constant · ×0 files · ×0 uses

```python
Frame
```

<a id="interface-INVALID_INPUT"></a>

**`INVALID_INPUT`** · `src/backend/thread_feed.py:37` · constant · ×0 files · ×0 uses

```python
INVALID_INPUT
```

<a id="interface-NoticeView"></a>

**`NoticeView`** · `src/backend/thread_feed.py:201-206` · class · ×0 files · ×0 uses

```python
class NoticeView(ContractModel)
```

<a id="interface-SUMMARY_EVENT_TYPES"></a>

**`SUMMARY_EVENT_TYPES`** · `src/backend/thread_feed.py:39` · constant · ×0 files · ×0 uses

```python
SUMMARY_EVENT_TYPES
```

<a id="interface-SubscribeFrame"></a>

**`SubscribeFrame`** · `src/backend/thread_feed.py:133-136` · class · ×0 files · ×0 uses

```python
class SubscribeFrame(ContractModel)
```

<a id="interface-UnsubscribeFrame"></a>

**`UnsubscribeFrame`** · `src/backend/thread_feed.py:139-141` · class · ×0 files · ×0 uses

```python
class UnsubscribeFrame(ContractModel)
```

<a id="interface-announce_changed"></a>

**`announce_changed`** · `src/backend/thread_feed.py:306-309` · function · ×0 files · ×0 uses

```python
def announce_changed(user_id: UUID, *thread_ids: str) -> None
```

Tell the user's sockets in this process that these threads' summaries changed.

<a id="interface-log"></a>

**`log`** · `src/backend/thread_feed.py:31` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-serve"></a>

**`serve`** · `src/backend/thread_feed.py:312-339` · function · ×0 files · ×0 uses

```python
async def serve(websocket: WebSocket, pool: ConnectionPool, user_id: UUID) -> None
```

Handle the user's accepted socket until the browser leaves; a frame of no known shape closes it.
