# `src/backend/preview_gate.py`

Identity gate proxying every factory preview through one loopback port, admitting only host-capable logins.

Routes `/preview/<port>/...` (path kept) and `/preview-api/<port>/...` (prefix stripped) to loopback previews in `PREVIEW_PORTS`, HTTP and WebSocket. Upstream sees its own Host/Origin and no Tailnet identity headers.

Consumes:
- lib.factory_preview.PREVIEW_PORTS
- backend.identity (development_login, has_host_access, CAPABILITIES_HEADER)
- backend.reverse_proxy (LOGIN_HEADER `tailscale-user-login`)

Provides:
- is_allowed(connection): `login = Tailscale-User-Login header or development_login()`; allowed when login is non-empty and (login == development_login() or the `Tailscale-App-Capabilities` JSON grants `gigachad.local/cap/host`)
- app (Starlette) started as `uvicorn backend.preview_gate:app --port 30185`

Invariants:
- Development (`GIGACHAD_ENV=development`, `GIGACHAD_DEV_USER` set): a request with no login header passes as the dev login
- Production: `development_login()` is None, so a request without both the login header and the host capability gets 403 (websocket: close 1008)
- The gate trusts the headers it receives; it binds 127.0.0.1 and relies on Tailscale Serve to inject them

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/identity.py`](identity.py.md)
- [`src/backend/reverse_proxy.py`](reverse_proxy.py.md)
- [`src/lib/factory_preview.py`](../lib/factory_preview.py.md)
- [`src/lib/upstream.py`](../lib/upstream.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`app`](#interface-app) | constant | ×0 | ×0 |  | `src/backend/preview_gate.py:124-127` |
| [`is_allowed`](#interface-is_allowed) | function | ×0 | ×0 | Whether the request comes from the local dev login or a Tailnet login holding the host capability. | `src/backend/preview_gate.py:48-51` |
| [`lifespan`](#interface-lifespan) | function | ×0 | ×0 |  | `src/backend/preview_gate.py:117-121` |
| [`proxy`](#interface-proxy) | function | ×0 | ×0 |  | `src/backend/preview_gate.py:79-94` |
| [`proxy_websocket`](#interface-proxy_websocket) | function | ×0 | ×0 |  | `src/backend/preview_gate.py:97-113` |
| [`upstream_target`](#interface-upstream_target) | function | ×0 | ×0 | Loopback authority (`127.0.0.1:&lt;port>`) and request target of the preview a path names, None for any other path. | `src/backend/preview_gate.py:54-68` |

<a id="interface-app"></a>

**`app`** · `src/backend/preview_gate.py:124-127` · constant · ×0 files · ×0 uses

```python
app
```

<a id="interface-is_allowed"></a>

**`is_allowed`** · `src/backend/preview_gate.py:48-51` · function · ×0 files · ×0 uses

```python
def is_allowed(connection: HTTPConnection) -> bool
```

Whether the request comes from the local dev login or a Tailnet login holding the host capability.

<a id="interface-lifespan"></a>

**`lifespan`** · `src/backend/preview_gate.py:117-121` · function · ×0 files · ×0 uses

```python
async def lifespan(app: Starlette) -> AsyncIterator[None]
```

<a id="interface-proxy"></a>

**`proxy`** · `src/backend/preview_gate.py:79-94` · function · ×0 files · ×0 uses

```python
async def proxy(request: Request) -> Response
```

<a id="interface-proxy_websocket"></a>

**`proxy_websocket`** · `src/backend/preview_gate.py:97-113` · function · ×0 files · ×0 uses

```python
async def proxy_websocket(websocket: WebSocket) -> None
```

<a id="interface-upstream_target"></a>

**`upstream_target`** · `src/backend/preview_gate.py:54-68` · function · ×0 files · ×0 uses

```python
def upstream_target(connection: HTTPConnection) -> tuple[str, str] | None
```

Loopback authority (`127.0.0.1:<port>`) and request target of the preview a path names, None for any other path.

Examples
--------
`/preview/8101/_next/x.js?v=1` -> `("127.0.0.1:8101", "/preview/8101/_next/x.js?v=1")`
`/preview-api/8100/api/config` -> `("127.0.0.1:8100", "/api/config")`
