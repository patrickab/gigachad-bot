# `src/backend/sync.py`

Passes database change notifications on to each user's open browser tabs, so devices stay in sync.

A database trigger announces each change on a PostgreSQL channel. One listening connection per process receives them and hands each to the open event streams of the user concerned. The file also holds the background listening that other change fan-outs of the backend build on, with its reconnect rule.

Consumes:
- PostgreSQL notifications on channel `gigachad_changes`: JSON metadata with the user id, in rising sequence order per user

Provides:
- A live stream of one user's changes that ends when changes may have been missed, so its client resumes from the last one it saw
- A base for following a source in the background and one for listening to one kind of database change, which ends its consumers' connections after a lost listener

Invariants:
- Notifications carry metadata only, never the changed content
- Closing a subscriber discards its whole queue: delivering a change after a discarded one would move the client's cursor past the lost one
- After a listener failure consumers are disconnected only once the new LISTEN stands: a client that resumed earlier could miss a change again

State:
- One listening connection and the queues of all subscribers, in memory and per process

Facts:
- A subscriber more than 256 events behind is closed and has to reconnect: the change feed with `?since=<seq>`, a canvas stream with `?sinceRevision=<revision>`
- A failed or ended listener is retried every second; changes in between are not replayed here, the resuming clients read them from the database
- The first successful LISTEN closes nobody, unless an attempt before it failed
- Starting a listener waits for its first attempt, successful or failed; a second start while it runs returns at once

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/lib/foundation/background.py`](../lib/foundation/background.py.md)
- [`src/lib/storage/changes.py`](../lib/storage/changes.py.md)
- [`src/lib/storage/postgres_pool.py`](../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/routes/canvases.py`](routes/canvases.py.md)
- [`src/backend/routes/sync.py`](routes/sync.py.md)
- [`src/backend/server.py`](server.py.md)
- [`src/backend/thread_feed.py`](thread_feed.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_change_broker`](#interface-get_change_broker) | function | ×3 | ×4 | The broker all streams of this process share. | `src/backend/sync.py:173-175` |
| [`BackgroundWatch`](#interface-BackgroundWatch) | class | ×0 | ×0 | Follows a source in the background from `start` to `stop`; a new start may come while the last run still ends. | `src/backend/sync.py:45-68` |
| [`ChangeBroker`](#interface-ChangeBroker) | class | ×0 | ×0 | Listens for committed changes and hands each to the subscribers of its user. | `src/backend/sync.py:107-167` |
| [`ChangeListener`](#interface-ChangeListener) | class | ×0 | ×0 | Listens for one kind of database change, reconnecting when that fails; ready once its first attempt is over. | `src/backend/sync.py:71-104` |
| [`QUEUE_MAXSIZE`](#interface-QUEUE_MAXSIZE) | constant | ×0 | ×0 |  | `src/backend/sync.py:27` |
| [`RETRY_SECONDS`](#interface-RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/backend/sync.py:29` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/backend/sync.py:31` |

<a id="interface-get_change_broker"></a>

**`get_change_broker`** · `src/backend/sync.py:173-175` · function · ×3 files · ×4 uses

```python
def get_change_broker() -> ChangeBroker
```

The broker all streams of this process share.

<a id="interface-BackgroundWatch"></a>

**`BackgroundWatch`** · `src/backend/sync.py:45-68` · class · ×0 files · ×0 uses

```python
class BackgroundWatch(ABC)
```

Follows a source in the background from `start` to `stop`; a new start may come while the last run still ends.

<a id="interface-ChangeBroker"></a>

**`ChangeBroker`** · `src/backend/sync.py:107-167` · class · ×0 files · ×0 uses

```python
class ChangeBroker(ChangeListener[str])
```

Listens for committed changes and hands each to the subscribers of its user.

<a id="interface-ChangeListener"></a>

**`ChangeListener`** · `src/backend/sync.py:71-104` · class · ×0 files · ×0 uses

```python
class ChangeListener[Payload](BackgroundWatch)
```

Listens for one kind of database change, reconnecting when that fails; ready once its first attempt is over.

<a id="interface-QUEUE_MAXSIZE"></a>

**`QUEUE_MAXSIZE`** · `src/backend/sync.py:27` · constant · ×0 files · ×0 uses

```python
QUEUE_MAXSIZE
```

<a id="interface-RETRY_SECONDS"></a>

**`RETRY_SECONDS`** · `src/backend/sync.py:29` · constant · ×0 files · ×0 uses

```python
RETRY_SECONDS
```

<a id="interface-logger"></a>

**`logger`** · `src/backend/sync.py:31` · constant · ×0 files · ×0 uses

```python
logger
```
