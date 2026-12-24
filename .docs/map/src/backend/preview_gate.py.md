# `src/backend/preview_gate.py`

Access gate in front of factory previews: lets only the owner's browser reach a task's running app.
Entry: Preview gate, run with uvicorn on port 30185

The agent factory runs a copy of the app for each task so that its result can be tried. A preview executes the agent's code as the host user, so this separate server checks the login and then forwards to the right preview by URL path.

Consumes:
- Previews on loopback ports reserved for the factory
- The login and capability headers of Tailscale Serve

Provides:
- `/preview/<port>/...` to a preview's frontend with the path kept, `/preview-api/<port>/...` to its backend with the prefix removed
- Unbuffered HTTP and WebSocket forwarding

Invariants:
- Only the development login or a login with the host capability passes; everyone else gets 403
- It runs on an origin of its own, so preview code never shares one with the real backend
- Identity headers are never forwarded to a preview
- Only the reserved preview ports are reachable, no other local port

Facts:
- `Host` and `Origin` are rewritten to the preview's own address, because its servers refuse others
- The browser's `Origin` is never checked, for HTTP or WebSockets, and the rewrite makes any origin look trusted to the preview's backend, whose own origin check therefore does not protect it behind the gate
- There is no read timeout: pages compile on first request and chats stream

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
