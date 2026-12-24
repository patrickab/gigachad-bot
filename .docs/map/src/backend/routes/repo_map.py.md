# `src/backend/routes/repo_map.py`

Shows the machine's repository map viewer inside the app, as a read-only proxy on the backend.

The map viewer (repo-map explorer) is a service of its own on the host, which listens on the loopback address and is meant to be published to the tailnet by Tailscale Serve. Passing its page through the backend makes it open wherever the app does.

Consumes:
- The explorer service at `REPO_MAP_EXPLORER_URL`, by default `http://127.0.0.1:4350`
- The host access check, since the explorer lists every mapped repository of the host with its path

Provides:
- The explorer's page, assets and documents under `/api/repo-map/explorer/`

Invariants:
- The page's address must end with the `/` after `explorer`: the page requests everything relative to itself
- Every route here requires host access

Facts:
- An unreachable explorer answers 503, its own refusals keep their status; both come as plain text, which the page shows as it is
- Of the explorer's response headers only the content type is passed on
- Only GET is proxied, and the route is left out of the API schema

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/addresses.py`](../../lib/addresses.py.md)
- [`src/lib/upstream.py`](../../lib/upstream.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`explorer`](#interface-explorer) | constant | ×0 | ×0 |  | `src/backend/routes/repo_map.py:16-18` |
| [`read_explorer`](#interface-read_explorer) | function | ×0 | ×0 | The explorer's page, one of its assets or one of its documents. | `src/backend/routes/repo_map.py:24-32` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/repo_map.py:20` |

<a id="interface-explorer"></a>

**`explorer`** · `src/backend/routes/repo_map.py:16-18` · constant · ×0 files · ×0 uses

```python
explorer
```

<a id="interface-read_explorer"></a>

**`read_explorer`** · `src/backend/routes/repo_map.py:24-32` · function · ×0 files · ×0 uses

```python
async def read_explorer(path: str, request: Request) -> Response
```

The explorer's page, one of its assets or one of its documents.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/repo_map.py:20` · constant · ×0 files · ×0 uses

```python
router
```
