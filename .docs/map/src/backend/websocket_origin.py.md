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
| [`POLICY_VIOLATION`](#interface-POLICY_VIOLATION) | constant | ×8 | ×13 |  | `src/backend/websocket_origin.py:43` |
| [`is_allowed_websocket`](#interface-is_allowed_websocket) | function | ×8 | ×9 | Whether *websocket* may be accepted: its `Origin` is trusted and, when given, the *identity* holds host access. | `src/backend/websocket_origin.py:147-149` |
| [`KnownHostMiddleware`](#interface-KnownHostMiddleware) | class | ×2 | ×2 | Refuse every HTTP request (403) and WebSocket whose `Host` is not known, before anything reads its headers. | `src/backend/websocket_origin.py:90-114` |
| [`require_trusted_request`](#interface-require_trusted_request) | function | ×2 | ×2 | Dependency answering 403 to a request that is not `is_trusted_request`. | `src/backend/websocket_origin.py:180-183` |
| [`CROSS_SITE_REFUSED`](#interface-CROSS_SITE_REFUSED) | constant | ×1 | ×1 |  | `src/backend/websocket_origin.py:44` |
| [`ForeignOriginMiddleware`](#interface-ForeignOriginMiddleware) | class | ×1 | ×1 | Answer 403 to every HTTP request whose `Origin` is present and not trusted, before it reaches a route. | `src/backend/websocket_origin.py:132-144` |
| [`is_loopback_url`](#interface-is_loopback_url) | function | ×1 | ×1 | Whether *url* names this machine by a loopback name, on any port; a malformed one does not. | `src/backend/websocket_origin.py:66-68` |
| [`is_sent_by_another_site`](#interface-is_sent_by_another_site) | function | ×1 | ×1 | Whether `Sec-Fetch-Site` names another site on a request without `Origin`. | `src/backend/websocket_origin.py:168-177` |
| [`is_known_host`](#interface-is_known_host) | function | ×0 | ×0 | Whether a `Host` header names loopback, an address listed in `GIGACHAD_CORS_ORIGINS` or *machine_host*, on any port. | `src/backend/websocket_origin.py:71-77` |
| [`is_trusted_origin`](#interface-is_trusted_origin) | function | ×0 | ×0 | Allow-listed origins, or loopback ones while CORS is the `*` default. | `src/backend/websocket_origin.py:117-129` |
| [`is_trusted_request`](#interface-is_trusted_request) | function | ×0 | ×0 | Whether *request* comes from the app's own pages: a trusted `Origin`, or for a read without one a request no other site… | `src/backend/websocket_origin.py:152-160` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/websocket_origin.py:40` |

<a id="interface-POLICY_VIOLATION"></a>

**`POLICY_VIOLATION`** · `src/backend/websocket_origin.py:43` · constant · ×8 files · ×13 uses

```python
POLICY_VIOLATION
```

<a id="interface-is_allowed_websocket"></a>

**`is_allowed_websocket`** · `src/backend/websocket_origin.py:147-149` · function · ×8 files · ×9 uses

```python
def is_allowed_websocket(websocket: WebSocket, identity: RequestIdentity | None = None) -> bool
```

Whether *websocket* may be accepted: its `Origin` is trusted and, when given, the *identity* holds host access.

<a id="interface-KnownHostMiddleware"></a>

**`KnownHostMiddleware`** · `src/backend/websocket_origin.py:90-114` · class · ×2 files · ×2 uses

```python
class KnownHostMiddleware
```

Refuse every HTTP request (403) and WebSocket whose `Host` is not known, before anything reads its headers.

Learns this machine's Tailscale name when the server starts the app: the name is unknown while no lifespan ran.

<a id="interface-require_trusted_request"></a>

**`require_trusted_request`** · `src/backend/websocket_origin.py:180-183` · function · ×2 files · ×2 uses

```python
def require_trusted_request(request: Request) -> None
```

Dependency answering 403 to a request that is not `is_trusted_request`.

<a id="interface-CROSS_SITE_REFUSED"></a>

**`CROSS_SITE_REFUSED`** · `src/backend/websocket_origin.py:44` · constant · ×1 files · ×1 uses

```python
CROSS_SITE_REFUSED
```

<a id="interface-ForeignOriginMiddleware"></a>

**`ForeignOriginMiddleware`** · `src/backend/websocket_origin.py:132-144` · class · ×1 files · ×1 uses

```python
class ForeignOriginMiddleware
```

Answer 403 to every HTTP request whose `Origin` is present and not trusted, before it reaches a route.

<a id="interface-is_loopback_url"></a>

**`is_loopback_url`** · `src/backend/websocket_origin.py:66-68` · function · ×1 files · ×1 uses

```python
def is_loopback_url(url: str) -> bool
```

Whether *url* names this machine by a loopback name, on any port; a malformed one does not.

<a id="interface-is_sent_by_another_site"></a>

**`is_sent_by_another_site`** · `src/backend/websocket_origin.py:168-177` · function · ×1 files · ×1 uses

```python
def is_sent_by_another_site(connection: HTTPConnection) -> bool
```

Whether `Sec-Fetch-Site` names another site on a request without `Origin`.

- With an `Origin`, `ForeignOriginMiddleware` or the socket's own check decides: the app's pages may be on another site
- Without either header it comes from a script or service

<a id="interface-is_known_host"></a>

**`is_known_host`** · `src/backend/websocket_origin.py:71-77` · function · ×0 files · ×0 uses

```python
def is_known_host(host: str | None, machine_host: str | None) -> bool
```

Whether a `Host` header names loopback, an address listed in `GIGACHAD_CORS_ORIGINS` or *machine_host*, on any port.

<a id="interface-is_trusted_origin"></a>

**`is_trusted_origin`** · `src/backend/websocket_origin.py:117-129` · function · ×0 files · ×0 uses

```python
def is_trusted_origin(origin: str | None) -> bool
```

Allow-listed origins, or loopback ones while CORS is the `*` default.

CORS does not cover WebSockets, and a terminal is code execution on this host,
so any page a user visits must not be able to open one.

<a id="interface-is_trusted_request"></a>

**`is_trusted_request`** · `src/backend/websocket_origin.py:152-160` · function · ×0 files · ×0 uses

```python
def is_trusted_request(request: Request) -> bool
```

Whether *request* comes from the app's own pages: a trusted `Origin`, or for a read without one a request no other site sent.

<a id="interface-log"></a>

**`log`** · `src/backend/websocket_origin.py:40` · constant · ×0 files · ×0 uses

```python
log
```
