# `src/backend/websocket_origin.py`

Decides which web pages may send requests or open sockets to the backend, to stop hostile sites.

Identity comes from the network, not a cookie, so any page the user visits carries their login. CORS keeps such a page from reading answers but not from sending requests or opening a WebSocket, and a terminal socket is code execution on the host. One check refuses such pages for every HTTP route of the app; WebSockets and requests that name no origin have checks of their own here.

Consumes:
- The allowed origins and the desktop app's origin from the settings
- The browser headers `Origin` and `Sec-Fetch-Site`

Provides:
- The app-wide middleware that answers 403 to an HTTP request with an untrusted `Origin`, before its route runs
- A check for WebSocket upgrades, optionally with host access
- The `Sec-Fetch-Site` check for requests without `Origin` that host routes apply through `host_access_only`
- A stricter route dependency for Jupyter and plugins, answering 403 also to a change without an `Origin`
- The one test for loopback host names, which the development login uses too

Invariants:
- The middleware lets WebSockets pass unchecked: a socket route has to ask `is_allowed_websocket` itself, which refuses a socket without `Origin`
- On a host route a request without `Origin` is refused when `Sec-Fetch-Site` names another site, except a GET or HEAD of an embedded address
- On a route with the stricter dependency a change needs a trusted `Origin`; without one only a GET or HEAD passes whose `Sec-Fetch-Site` is absent, `same-origin` or `none`

Facts:
- The `Sec-Fetch-Site` check passes any request that has an `Origin`: used outside the app's middleware it does not refuse a foreign origin
- The app's page is often on another site than the backend, and an image, frame or link names no `Origin`: a new host address used that way answers 403 until it is added to the embedded paths
- A request with neither header counts as a script or service and passes the host route check
- While the origin list is the `*` default, only loopback pages and the desktop app are trusted: `*` does not open these checks

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/identity.py`](identity.py.md)
- [`src/config.py`](../config.py.md)

## Imported by

- [`src/backend/identity.py`](identity.py.md)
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
| [`POLICY_VIOLATION`](#interface-POLICY_VIOLATION) | constant | ×7 | ×11 |  | `src/backend/websocket_origin.py:26` |
| [`is_allowed_websocket`](#interface-is_allowed_websocket) | function | ×7 | ×8 | Whether *websocket* may be accepted: its `Origin` is trusted and, when given, the *identity* holds host access. | `src/backend/websocket_origin.py:56-58` |
| [`require_trusted_request`](#interface-require_trusted_request) | function | ×2 | ×2 | Dependency answering 403 to a request that is not `is_trusted_request`. | `src/backend/websocket_origin.py:86-89` |
| [`CROSS_SITE_REFUSED`](#interface-CROSS_SITE_REFUSED) | constant | ×1 | ×1 |  | `src/backend/websocket_origin.py:27` |
| [`is_sent_by_another_site`](#interface-is_sent_by_another_site) | function | ×1 | ×1 | Whether a page outside the app sent the request; one without browser headers comes from a script or service and is not. | `src/backend/websocket_origin.py:77-83` |
| [`is_trusted_origin`](#interface-is_trusted_origin) | function | ×0 | ×0 | Allow-listed origins, or loopback ones while CORS is the `*` default. | `src/backend/websocket_origin.py:41-53` |
| [`is_trusted_request`](#interface-is_trusted_request) | function | ×0 | ×0 | Whether *request* comes from the app's own pages: a trusted `Origin`, or for a read without one a request no other site… | `src/backend/websocket_origin.py:61-69` |

<a id="interface-POLICY_VIOLATION"></a>

**`POLICY_VIOLATION`** · `src/backend/websocket_origin.py:26` · constant · ×7 files · ×11 uses

```python
POLICY_VIOLATION
```

<a id="interface-is_allowed_websocket"></a>

**`is_allowed_websocket`** · `src/backend/websocket_origin.py:56-58` · function · ×7 files · ×8 uses

```python
def is_allowed_websocket(websocket: WebSocket, identity: RequestIdentity | None = None) -> bool
```

Whether *websocket* may be accepted: its `Origin` is trusted and, when given, the *identity* holds host access.

<a id="interface-require_trusted_request"></a>

**`require_trusted_request`** · `src/backend/websocket_origin.py:86-89` · function · ×2 files · ×2 uses

```python
def require_trusted_request(request: Request) -> None
```

Dependency answering 403 to a request that is not `is_trusted_request`.

<a id="interface-CROSS_SITE_REFUSED"></a>

**`CROSS_SITE_REFUSED`** · `src/backend/websocket_origin.py:27` · constant · ×1 files · ×1 uses

```python
CROSS_SITE_REFUSED
```

<a id="interface-is_sent_by_another_site"></a>

**`is_sent_by_another_site`** · `src/backend/websocket_origin.py:77-83` · function · ×1 files · ×1 uses

```python
def is_sent_by_another_site(connection: HTTPConnection) -> bool
```

Whether a page outside the app sent the request; one without browser headers comes from a script or service and is not.

<a id="interface-is_trusted_origin"></a>

**`is_trusted_origin`** · `src/backend/websocket_origin.py:41-53` · function · ×0 files · ×0 uses

```python
def is_trusted_origin(origin: str | None) -> bool
```

Allow-listed origins, or loopback ones while CORS is the `*` default.

CORS does not cover WebSockets, and a terminal is code execution on this host,
so any page a user visits must not be able to open one.

<a id="interface-is_trusted_request"></a>

**`is_trusted_request`** · `src/backend/websocket_origin.py:61-69` · function · ×0 files · ×0 uses

```python
def is_trusted_request(request: Request) -> bool
```

Whether *request* comes from the app's own pages: a trusted `Origin`, or for a read without one a request no other site sent.
