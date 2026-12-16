# `src/backend/routes/sync.py`

Server-sent delivery of the Postgres change log.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/sync.py`](../sync.py.md)
- [`src/lib/changes.py`](../../lib/changes.py.md)
- [`src/lib/postgres_pool.py`](../../lib/postgres_pool.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/sync.py:38` |
| [`stream_changes`](#interface-stream_changes) | function | ×0 | ×0 | Replay missed changes (or announce the head cursor without `since`), then stream live ones, for the requesting user… | `src/backend/routes/sync.py:46-72` |

<a id="interface-router"></a>

**`router`** · `src/backend/routes/sync.py:38` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-stream_changes"></a>

**`stream_changes`** · `src/backend/routes/sync.py:46-72` · function · ×0 files · ×0 uses

```python
async def stream_changes(
    since: int | None = Query(default=None, ge=0),
    identity: RequestIdentity = Depends(get_request_identity),
) -> EventSourceResponse
```

Replay missed changes (or announce the head cursor without `since`), then stream live ones, for the requesting user only.
