# `src/backend/websocket_origin.py`

Decides which web pages may open sockets or send host requests to the backend, to stop hostile sites.

Identity comes from the network, not a cookie, so any page the user visits carries their login. CORS keeps such a page from reading answers but not from sending requests or opening a WebSocket, and a terminal socket is code execution on the host. These checks close that gap for the backend's WebSockets and for every HTTP route that needs host access; Jupyter and plugin routes add a stricter one.

Consumes:
- The allowed origins and the desktop app's origin from the settings
- The browser headers `Origin` and `Sec-Fetch-Site`

Provides:
- A check for WebSocket upgrades, optionally with host access
- The check for requests of another site that every host route applies through `host_access_only`
- A stricter route dependency for Jupyter and plugins, answering 403 also to a change without an `Origin`

Invariants:
- On a host route an untrusted `Origin` is always refused; without an `Origin` a request is refused when `Sec-Fetch-Site` names another site, except a GET or HEAD of an embedded address
- On a route with the stricter dependency a change needs a trusted `Origin`; without one only a GET or HEAD passes whose `Sec-Fetch-Site` is absent, `same-origin` or `none`
- A WebSocket without `Origin` is refused

Facts:
- The app's page is often on another site than the backend, and an image, frame or link names no `Origin`: a new host address used that way answers 403 until it is added to the embedded paths
- A request with neither header counts as a script or service and passes the host route check
- While the origin list is the `*` default, only loopback pages and the desktop app are trusted: `*` does not open these checks

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/identity.py`](identity.py.md)
- [`src/config.py`](../config.py.md)

## Imported by

- [`src/backend/routes/factory.py`](routes/factory.py.md)
- [`src/backend/routes/file_watch.py`](routes/file_watch.py.md)
- [`src/backend/routes/jupyter.py`](routes/jupyter.py.md)
- [`src/backend/routes/neovim.py`](routes/neovim.py.md)
- [`src/backend/routes/plugins.py`](routes/plugins.py.md)
- [`src/backend/routes/terminal.py`](routes/terminal.py.md)
- [`src/backend/routes/threads.py`](routes/threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`POLICY_VIOLATION`](#interface-POLICY_VIOLATION) | constant | ×7 | ×11 |  | `src/backend/websocket_origin.py:18` |
| [`is_allowed_websocket`](#interface-is_allowed_websocket) | function | ×7 | ×8 | Whether *websocket* may be accepted: its `Origin` is trusted and, when given, the *identity* holds host access. | `src/backend/websocket_origin.py:37-39` |
| [`require_trusted_request`](#interface-require_trusted_request) | function | ×2 | ×2 | Dependency answering 403 to a request that is not `is_trusted_request`. | `src/backend/websocket_origin.py:53-56` |
| [`is_trusted_origin`](#interface-is_trusted_origin) | function | ×0 | ×0 | Allow-listed origins, or loopback ones while CORS is the `*` default. | `src/backend/websocket_origin.py:22-34` |
| [`is_trusted_request`](#interface-is_trusted_request) | function | ×0 | ×0 | Whether *request* comes from the app's own pages: a trusted `Origin`, or for a read without one a request no other site… | `src/backend/websocket_origin.py:42-50` |

<a id="interface-POLICY_VIOLATION"></a>

**`POLICY_VIOLATION`** · `src/backend/websocket_origin.py:18` · constant · ×7 files · ×11 uses

```python
POLICY_VIOLATION
```

<a id="interface-is_allowed_websocket"></a>

**`is_allowed_websocket`** · `src/backend/websocket_origin.py:37-39` · function · ×7 files · ×8 uses

```python
def is_allowed_websocket(websocket: WebSocket, identity: RequestIdentity | None = None) -> bool
```

Whether *websocket* may be accepted: its `Origin` is trusted and, when given, the *identity* holds host access.

<a id="interface-require_trusted_request"></a>

**`require_trusted_request`** · `src/backend/websocket_origin.py:53-56` · function · ×2 files · ×2 uses

```python
def require_trusted_request(request: Request) -> None
```

Dependency answering 403 to a request that is not `is_trusted_request`.

<a id="interface-is_trusted_origin"></a>

**`is_trusted_origin`** · `src/backend/websocket_origin.py:22-34` · function · ×0 files · ×0 uses

```python
def is_trusted_origin(origin: str | None) -> bool
```

Allow-listed origins, or loopback ones while CORS is the `*` default.

CORS does not cover WebSockets, and a terminal is code execution on this host,
so any page a user visits must not be able to open one.

<a id="interface-is_trusted_request"></a>

**`is_trusted_request`** · `src/backend/websocket_origin.py:42-50` · function · ×0 files · ×0 uses

```python
def is_trusted_request(request: Request) -> bool
```

Whether *request* comes from the app's own pages: a trusted `Origin`, or for a read without one a request no other site sent.
