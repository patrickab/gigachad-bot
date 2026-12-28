# `src/backend/routes/repo_map.py`

Shows the machine's repository map viewer inside the app, as a read-only proxy on the backend.

The map viewer (repo-map explorer) is a service of its own on the host, which listens on the loopback address and is meant to be published to the tailnet by Tailscale Serve. Passing its page through the backend makes it open wherever the app does.

Consumes:
- The explorer service at `REPO_MAP_EXPLORER_URL`, by default `http://127.0.0.1:4350`
- The host access check, since the explorer lists every mapped repository of the host with its path

Provides:
- The explorer's page, assets and documents under `/api/repo-map/explorer/`
- Revalidation by the explorer: a request naming the revision it holds gets the explorer's 304, so no document is built for an unchanged map

Invariants:
- The page's address must end with the `/` after `explorer`: the page requests everything relative to itself
- Every route here requires host access

Facts:
- An unreachable explorer answers 503, its own refusals keep their status; both come as plain text, which the page shows as it is
- The explorer's ETag goes to the browser marked weak (`W/`), so `TransferMiddleware` keeps it and still gzips the body
- The `W/` mark is stripped from `If-None-Match` before forwarding: the explorer compares its own revision without it
- Of the explorer's response headers only the content type and the ETag are passed on; of the request's headers only `If-None-Match`
- Only GET is proxied, and the route is left out of the API schema

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/foundation/addresses.py`](../../lib/foundation/addresses.py.md)
- [`src/lib/foundation/upstream.py`](../../lib/foundation/upstream.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`explorer`](#interface-explorer) | constant | ×0 | ×0 |  | `src/backend/routes/repo_map.py:13-15` |
| [`read_explorer`](#interface-read_explorer) | function | ×0 | ×0 | The explorer's answer, a refusal with its status and message as plain text. 503 when it cannot be reached. | `src/backend/routes/repo_map.py:22-37` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/repo_map.py:18` |

<a id="interface-explorer"></a>

**`explorer`** · `src/backend/routes/repo_map.py:13-15` · constant · ×0 files · ×0 uses

```python
explorer
```

<a id="interface-read_explorer"></a>

**`read_explorer`** · `src/backend/routes/repo_map.py:22-37` · function · ×0 files · ×0 uses

```python
async def read_explorer(path: str, request: Request) -> Response
```

The explorer's answer, a refusal with its status and message as plain text. 503 when it cannot be reached.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/repo_map.py:18` · constant · ×0 files · ×0 uses

```python
router
```
