# `src/backend/sync.py`

Passes database change notifications on to each user's open browser tabs, so devices stay in sync.

A database trigger announces each change on a PostgreSQL channel. One listening connection per process receives them and hands each to the open event streams of the user concerned.

Consumes:
- PostgreSQL notifications on channel `gigachad_changes`: JSON metadata with the user id, in rising sequence order per user

Provides:
- A live stream of one user's changes that ends when changes may have been missed, so its client resumes from the last one it saw

Invariants:
- Notifications carry metadata only, never the changed content
- Closing a subscriber discards its whole queue: delivering a change after a discarded one would move the client's cursor past the lost one
- After a listener failure subscribers are closed only once the new LISTEN stands: a client that resumed earlier could miss a change again

State:
- One listening connection and the queues of all subscribers, in memory and per process

Facts:
- A subscriber more than 256 events behind is closed and has to reconnect: the change feed with `?since=<seq>`, a canvas stream with `?sinceRevision=<revision>`
- A lost connection is retried with growing pauses up to 30 seconds; changes in between are not replayed here, the resuming clients read them from the database
- The first successful LISTEN closes nobody, unless an attempt before it failed

## Directory

- [`src/backend/`](../backend.md)

## Imported by

- [`src/backend/routes/canvases.py`](routes/canvases.py.md)
- [`src/backend/routes/sync.py`](routes/sync.py.md)
- [`src/backend/server.py`](server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_change_broker`](#interface-get_change_broker) | function | ×3 | ×4 | Return the process-wide broker shared by every SSE subscriber. | `src/backend/sync.py:139-141` |
| [`CHANNEL`](#interface-CHANNEL) | constant | ×0 | ×0 |  | `src/backend/sync.py:24` |
| [`ChangeBroker`](#interface-ChangeBroker) | class | ×0 | ×0 | Owns the LISTEN connection and the per-user subscriber queues. | `src/backend/sync.py:48-133` |
| [`QUEUE_MAXSIZE`](#interface-QUEUE_MAXSIZE) | constant | ×0 | ×0 |  | `src/backend/sync.py:28` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/backend/sync.py:34` |

<a id="interface-get_change_broker"></a>

**`get_change_broker`** · `src/backend/sync.py:139-141` · function · ×3 files · ×4 uses

```python
def get_change_broker() -> ChangeBroker
```

Return the process-wide broker shared by every SSE subscriber.

<a id="interface-CHANNEL"></a>

**`CHANNEL`** · `src/backend/sync.py:24` · constant · ×0 files · ×0 uses

```python
CHANNEL
```

<a id="interface-ChangeBroker"></a>

**`ChangeBroker`** · `src/backend/sync.py:48-133` · class · ×0 files · ×0 uses

```python
class ChangeBroker
```

Owns the LISTEN connection and the per-user subscriber queues.

<a id="interface-QUEUE_MAXSIZE"></a>

**`QUEUE_MAXSIZE`** · `src/backend/sync.py:28` · constant · ×0 files · ×0 uses

```python
QUEUE_MAXSIZE
```

<a id="interface-logger"></a>

**`logger`** · `src/backend/sync.py:34` · constant · ×0 files · ×0 uses

```python
logger
```
