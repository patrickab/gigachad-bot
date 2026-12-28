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

## Imports

- [`src/lib/storage/changes.py`](../lib/storage/changes.py.md)
- [`src/lib/storage/postgres_pool.py`](../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/routes/canvases.py`](routes/canvases.py.md)
- [`src/backend/routes/sync.py`](routes/sync.py.md)
- [`src/backend/server.py`](server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_change_broker`](#interface-get_change_broker) | function | ×3 | ×4 | The broker all streams of this process share. | `src/backend/sync.py:136-138` |
| [`ChangeBroker`](#interface-ChangeBroker) | class | ×0 | ×0 | Listens for committed changes and hands each to the subscribers of its user. | `src/backend/sync.py:43-130` |
| [`QUEUE_MAXSIZE`](#interface-QUEUE_MAXSIZE) | constant | ×0 | ×0 |  | `src/backend/sync.py:24` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/backend/sync.py:30` |

<a id="interface-get_change_broker"></a>

**`get_change_broker`** · `src/backend/sync.py:136-138` · function · ×3 files · ×4 uses

```python
def get_change_broker() -> ChangeBroker
```

The broker all streams of this process share.

<a id="interface-ChangeBroker"></a>

**`ChangeBroker`** · `src/backend/sync.py:43-130` · class · ×0 files · ×0 uses

```python
class ChangeBroker
```

Listens for committed changes and hands each to the subscribers of its user.

<a id="interface-QUEUE_MAXSIZE"></a>

**`QUEUE_MAXSIZE`** · `src/backend/sync.py:24` · constant · ×0 files · ×0 uses

```python
QUEUE_MAXSIZE
```

<a id="interface-logger"></a>

**`logger`** · `src/backend/sync.py:30` · constant · ×0 files · ×0 uses

```python
logger
```
