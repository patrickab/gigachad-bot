# `src/backend/routes/sync.py`

Live stream that tells a user's open devices which of their documents and other resources changed.

The web app on a user's device keeps this stream open, while any of its views follows changes, to learn of writes made elsewhere. It replays what a device missed while disconnected, then passes on changes as they are committed; the device fetches the content through the resource's own API.

Consumes:
- The Postgres change log, read for the replay and for the current head
- The process's change broker, which delivers committed changes per user

Provides:
- Resume after a disconnect: a client sends the highest `seq` it applied as `since`
- Without `since`, a first `cursor` event with the current head: state read after it misses nothing, except a change that took a lower `seq` and committed later
- The writing device's id on each change event, null when the write named no device, so a client can ignore echoes of its own writes

Invariants:
- The live subscription opens before the replay or head query; the other order loses changes committed in between
- `seq` only grows within a stream: changes at or below the last delivered one are dropped as overlap, also one that took its `seq` earlier but committed later
- Events carry metadata only and only the requesting user's changes

Facts:
- The replay sends only the latest change of each resource, not every change since the cursor
- `moved_to` stands on the vacated old key's event, so a device showing the old key can follow a rename

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/sync.py`](../sync.py.md)
- [`src/lib/storage/changes.py`](../../lib/storage/changes.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/sync.py:18` |
| [`stream_changes`](#interface-stream_changes) | function | ×0 | ×0 | Stream the user's changes as `change` events: which resource changed, not its content. | `src/backend/routes/sync.py:26-57` |

<a id="interface-router"></a>

**`router`** · `src/backend/routes/sync.py:18` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-stream_changes"></a>

**`stream_changes`** · `src/backend/routes/sync.py:26-57` · function · ×0 files · ×0 uses

```python
async def stream_changes(
    since: int | None = Query(default=None, ge=0),
    identity: RequestIdentity = Depends(get_request_identity),
) -> EventSourceResponse
```

Stream the user's changes as `change` events: which resource changed, not its content.

- With `since`, the latest change of each resource after that `seq` comes first. A client resumes with the highest
  `seq` it applied
- Without it, a `cursor` event with the current `seq` comes first. State read after it misses no change
- `device_id` is the device that made the change, `moved_to` the new key on the event of a renamed resource's old key
