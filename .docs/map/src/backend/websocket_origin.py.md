# `src/backend/websocket_origin.py`

Decides under which host names the backend answers and which web pages may reach it, to stop hostile sites.

Identity comes from the network, not a cookie, so any page the user visits carries their login. CORS keeps such a page from reading answers but not from sending requests or opening a WebSocket, and a terminal socket is code execution on the host. A page whose own name resolves to this machine (DNS rebinding) even counts as same-origin and can forge the login headers, so requests under unknown host names are refused first, for the backend app and the preview gate alike.

Consumes:
- The allowed origins and the desktop app's origin from the settings
- This machine's name and tailnet from the machine settings, whose reader needs `bun` on PATH
- The browser headers `Host`, `Origin` and `Sec-Fetch-Site`

Provides:
- The middleware that refuses HTTP requests (403) and WebSockets (close 1008) with an unknown `Host`, used by the backend app and the preview gate
- The app-wide middleware that answers 403 to an HTTP request with an untrusted `Origin`, before its route runs
- A check for WebSocket upgrades, optionally with host access
- The `Sec-Fetch-Site` check for requests without `Origin` that host routes apply through `host_access_only`
- A stricter route dependency for Jupyter and plugins, answering 403 also to a change without an `Origin`
- The one test for loopback host names, which the development login uses too

Invariants:
- Known hosts are loopback names, the hosts of `GIGACHAD_CORS_ORIGINS` and `<name>.<tailnet>` of the machine settings, on any port; `*` in the list adds none
- The machine settings are read off the event loop, because their reader blocks on a subprocess
- The origin middleware lets WebSockets pass unchecked: a socket route has to ask `is_allowed_websocket` itself, which refuses a socket without `Origin`
- On a host route a request without `Origin` is refused when `Sec-Fetch-Site` names another site, except a GET or HEAD of an embedded address
- On a route with the stricter dependency a change needs a trusted `Origin`; without one only a GET or HEAD passes whose `Sec-Fetch-Site` is absent, `same-origin` or `none`

State:
- The machine's Tailscale name, kept in the host middleware from the start of the server on: a changed machine file needs a restart

Facts:
- The machine's name is learned from the lifespan event: a test client that skips the lifespan knows only loopback and listed hosts
- Starlette's test client sends `Host: testserver`, which is refused: a test of the real app sends a known host
- Unreadable machine settings are logged and leave loopback and the listed hosts working
- The `Sec-Fetch-Site` check passes any request that has an `Origin`: used outside the app's middleware it does not refuse a foreign origin
- The app's page is often on another site than the backend, and an image, frame or link names no `Origin`: a new host address used that way answers 403 until it is added to the embedded paths
- A request with neither `Origin` nor `Sec-Fetch-Site` counts as a script or service and passes the host route check
- While the origin list is the `*` default, only loopback pages and the desktop app are trusted: `*` does not open these checks

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/identity.py`](identity.py.md)
- [`src/config.py`](../config.py.md)
- [`src/lib/foundation/machine_settings.py`](../lib/foundation/machine_settings.py.md)

## Imported by

- [`src/backend/identity.py`](identity.py.md)
- [`src/backend/preview_gate.py`](preview_gate.py.md)
- [`src/backend/routes/canvases.py`](routes/canvases.py.md)
- [`src/backend/routes/factory.py`](routes/factory.py.md)
- [`src/backend/routes/file_watch.py`](routes/file_watch.py.md)
- [`src/backend/routes/jupyter.py`](routes/jupyter.py.md)
- [`src/backend/routes/neovim.py`](routes/neovim.py.md)
- [`src/backend/routes/plugins.py`](routes/plugins.py.md)
- [`src/backend/routes/terminal.py`](routes/terminal.py.md)
- [`src/backend/routes/threads.py`](routes/threads.py.md)
- [`src/backend/server.py`](server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`POLICY_VIOLATION`](#interface-POLICY_VIOLATION) | constant | ×8 | ×13 |  | `src/backend/websocket_origin.py:31` |
| [`is_allowed_websocket`](#interface-is_allowed_websocket) | function | ×8 | ×9 | Whether the socket's `Origin` is trusted and *identity*, when given, has host access. | `src/backend/websocket_origin.py:129-131` |
| [`KnownHostMiddleware`](#interface-KnownHostMiddleware) | class | ×2 | ×2 | Refuses every request and WebSocket under an unknown host name; a changed Tailscale name counts after a restart. | `src/backend/websocket_origin.py:77-100` |
| [`require_trusted_request`](#interface-require_trusted_request) | function | ×2 | ×2 | Route dependency that answers 403 to a request the app's own pages did not send. | `src/backend/websocket_origin.py:157-160` |
| [`CROSS_SITE_REFUSED`](#interface-CROSS_SITE_REFUSED) | constant | ×1 | ×1 |  | `src/backend/websocket_origin.py:32` |
| [`ForeignOriginMiddleware`](#interface-ForeignOriginMiddleware) | class | ×1 | ×1 | Answers 403 to every HTTP request that names an untrusted `Origin`: CORS only keeps a page from reading the answer. | `src/backend/websocket_origin.py:114-126` |
| [`is_loopback_url`](#interface-is_loopback_url) | function | ×1 | ×1 | Whether *url* is an address of this machine by a loopback name, on any port. | `src/backend/websocket_origin.py:53-55` |
| [`is_sent_by_another_site`](#interface-is_sent_by_another_site) | function | ×1 | ×1 | Whether another site's page sent the request without an `Origin`, other than to show an image, frame or link of the app. | `src/backend/websocket_origin.py:148-154` |
| [`is_known_host`](#interface-is_known_host) | function | ×0 | ×0 | Whether a `Host` header names loopback, a listed CORS origin or *machine_host*, on any port. | `src/backend/websocket_origin.py:58-64` |
| [`is_trusted_origin`](#interface-is_trusted_origin) | function | ×0 | ×0 | Whether the origin is the app's own: a listed one, or a loopback one while the list is the `*` default. | `src/backend/websocket_origin.py:103-111` |
| [`is_trusted_request`](#interface-is_trusted_request) | function | ×0 | ×0 | Whether the app's own pages sent the request: a change without an `Origin` counts as foreign. | `src/backend/websocket_origin.py:134-140` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/websocket_origin.py:29` |

<a id="interface-POLICY_VIOLATION"></a>

**`POLICY_VIOLATION`** · `src/backend/websocket_origin.py:31` · constant · ×8 files · ×13 uses

```python
POLICY_VIOLATION
```

<a id="interface-is_allowed_websocket"></a>

**`is_allowed_websocket`** · `src/backend/websocket_origin.py:129-131` · function · ×8 files · ×9 uses

```python
def is_allowed_websocket(websocket: WebSocket, identity: RequestIdentity | None = None) -> bool
```

Whether the socket's `Origin` is trusted and *identity*, when given, has host access.

<a id="interface-KnownHostMiddleware"></a>

**`KnownHostMiddleware`** · `src/backend/websocket_origin.py:77-100` · class · ×2 files · ×2 uses

```python
class KnownHostMiddleware
```

Refuses every request and WebSocket under an unknown host name; a changed Tailscale name counts after a restart.

<a id="interface-require_trusted_request"></a>

**`require_trusted_request`** · `src/backend/websocket_origin.py:157-160` · function · ×2 files · ×2 uses

```python
def require_trusted_request(request: Request) -> None
```

Route dependency that answers 403 to a request the app's own pages did not send.

<a id="interface-CROSS_SITE_REFUSED"></a>

**`CROSS_SITE_REFUSED`** · `src/backend/websocket_origin.py:32` · constant · ×1 files · ×1 uses

```python
CROSS_SITE_REFUSED
```

<a id="interface-ForeignOriginMiddleware"></a>

**`ForeignOriginMiddleware`** · `src/backend/websocket_origin.py:114-126` · class · ×1 files · ×1 uses

```python
class ForeignOriginMiddleware
```

Answers 403 to every HTTP request that names an untrusted `Origin`: CORS only keeps a page from reading the answer.

<a id="interface-is_loopback_url"></a>

**`is_loopback_url`** · `src/backend/websocket_origin.py:53-55` · function · ×1 files · ×1 uses

```python
def is_loopback_url(url: str) -> bool
```

Whether *url* is an address of this machine by a loopback name, on any port.

<a id="interface-is_sent_by_another_site"></a>

**`is_sent_by_another_site`** · `src/backend/websocket_origin.py:148-154` · function · ×1 files · ×1 uses

```python
def is_sent_by_another_site(connection: HTTPConnection) -> bool
```

Whether another site's page sent the request without an `Origin`, other than to show an image, frame or link of the app.

<a id="interface-is_known_host"></a>

**`is_known_host`** · `src/backend/websocket_origin.py:58-64` · function · ×0 files · ×0 uses

```python
def is_known_host(host: str | None, machine_host: str | None) -> bool
```

Whether a `Host` header names loopback, a listed CORS origin or *machine_host*, on any port.

<a id="interface-is_trusted_origin"></a>

**`is_trusted_origin`** · `src/backend/websocket_origin.py:103-111` · function · ×0 files · ×0 uses

```python
def is_trusted_origin(origin: str | None) -> bool
```

Whether the origin is the app's own: a listed one, or a loopback one while the list is the `*` default.

<a id="interface-is_trusted_request"></a>

**`is_trusted_request`** · `src/backend/websocket_origin.py:134-140` · function · ×0 files · ×0 uses

```python
def is_trusted_request(request: Request) -> bool
```

Whether the app's own pages sent the request: a change without an `Origin` counts as foreign.

<a id="interface-log"></a>

**`log`** · `src/backend/websocket_origin.py:29` · constant · ×0 files · ×0 uses

```python
log
```
