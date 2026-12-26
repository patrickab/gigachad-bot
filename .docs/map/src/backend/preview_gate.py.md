# `src/backend/preview_gate.py`

Access gate in front of factory previews: lets only logins with host access reach a preview's running app.
Entry: Preview gate, run with uvicorn on port 30185

The app's backend starts a copy of the app for a task on demand, so that its result can be tried. A preview executes the agent's code as the host user, so this separate server checks the login and then forwards to the right preview by URL path.

Consumes:
- Previews on loopback ports reserved for the factory
- The login and capability headers of Tailscale Serve
- The check for unknown host names in `src/backend/websocket_origin.py`

Provides:
- `/preview/<port>/...` to a preview's frontend with the path kept, `/preview-api/<port>/...` to its backend with the prefix removed
- Unbuffered HTTP and WebSocket forwarding

Invariants:
- A request or WebSocket with an unknown `Host` is refused before its login is read: sent straight to the loopback port, its identity headers can be forged
- Only the development login, given only to a request for a loopback host name, or a login with the host capability passes; everyone else gets 403
- It runs on an origin of its own, so preview code never shares one with the real backend
- Identity headers are never forwarded to a preview
- Only the reserved preview ports are reachable, no other local port

Facts:
- `Host` and `Origin` are rewritten to the preview's own address, because its servers refuse others
- The rewrite makes any origin look trusted to the preview's backend, so the gate checks the browser's `Origin` itself: a WebSocket needs the gate's own, and an HTTP request another site sent gets 403 unless it is a plain GET or HEAD navigation without `Origin`
- There is no read timeout: pages compile on first request and chats stream

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/identity.py`](identity.py.md)
- [`src/backend/reverse_proxy.py`](reverse_proxy.py.md)
- [`src/backend/websocket_origin.py`](websocket_origin.py.md)
- [`src/lib/foundation/addresses.py`](../lib/foundation/addresses.py.md)
- [`src/lib/foundation/upstream.py`](../lib/foundation/upstream.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`app`](#interface-app) | constant | ×0 | ×0 |  | `src/backend/preview_gate.py:149-153` |
| [`is_allowed`](#interface-is_allowed) | function | ×0 | ×0 | Whether the request comes from the local dev login or a Tailnet login holding the host capability. | `src/backend/preview_gate.py:55-58` |
| [`is_same_origin`](#interface-is_same_origin) | function | ×0 | ×0 | Whether the `Origin` a browser sent is the gate's own, the address the request itself went to. | `src/backend/preview_gate.py:61-64` |
| [`is_trusted_request`](#interface-is_trusted_request) | function | ×0 | ×0 | Whether no other site sent *request*, except as a plain navigation (a link, the app's preview frame). | `src/backend/preview_gate.py:67-73` |
| [`lifespan`](#interface-lifespan) | function | ×0 | ×0 |  | `src/backend/preview_gate.py:142-146` |
| [`proxy`](#interface-proxy) | function | ×0 | ×0 |  | `src/backend/preview_gate.py:101-118` |
| [`proxy_websocket`](#interface-proxy_websocket) | function | ×0 | ×0 |  | `src/backend/preview_gate.py:121-138` |
| [`upstream_target`](#interface-upstream_target) | function | ×0 | ×0 | Loopback authority (`127.0.0.1:&lt;port>`) and request target of the preview a path names, None for any other path. | `src/backend/preview_gate.py:76-90` |

<a id="interface-app"></a>

**`app`** · `src/backend/preview_gate.py:149-153` · constant · ×0 files · ×0 uses

```python
app
```

<a id="interface-is_allowed"></a>

**`is_allowed`** · `src/backend/preview_gate.py:55-58` · function · ×0 files · ×0 uses

```python
def is_allowed(connection: HTTPConnection) -> bool
```

Whether the request comes from the local dev login or a Tailnet login holding the host capability.

<a id="interface-is_same_origin"></a>

**`is_same_origin`** · `src/backend/preview_gate.py:61-64` · function · ×0 files · ×0 uses

```python
def is_same_origin(connection: HTTPConnection) -> bool
```

Whether the `Origin` a browser sent is the gate's own, the address the request itself went to.

<a id="interface-is_trusted_request"></a>

**`is_trusted_request`** · `src/backend/preview_gate.py:67-73` · function · ×0 files · ×0 uses

```python
def is_trusted_request(request: Request) -> bool
```

Whether no other site sent *request*, except as a plain navigation (a link, the app's preview frame).

<a id="interface-lifespan"></a>

**`lifespan`** · `src/backend/preview_gate.py:142-146` · function · ×0 files · ×0 uses

```python
async def lifespan(app: Starlette) -> AsyncIterator[None]
```

<a id="interface-proxy"></a>

**`proxy`** · `src/backend/preview_gate.py:101-118` · function · ×0 files · ×0 uses

```python
async def proxy(request: Request) -> Response
```

<a id="interface-proxy_websocket"></a>

**`proxy_websocket`** · `src/backend/preview_gate.py:121-138` · function · ×0 files · ×0 uses

```python
async def proxy_websocket(websocket: WebSocket) -> None
```

<a id="interface-upstream_target"></a>

**`upstream_target`** · `src/backend/preview_gate.py:76-90` · function · ×0 files · ×0 uses

```python
def upstream_target(connection: HTTPConnection) -> tuple[str, str] | None
```

Loopback authority (`127.0.0.1:<port>`) and request target of the preview a path names, None for any other path.

Examples
--------
`/preview/8101/_next/x.js?v=1` -> `("127.0.0.1:8101", "/preview/8101/_next/x.js?v=1")`
`/preview-api/8100/api/config` -> `("127.0.0.1:8100", "/api/config")`
