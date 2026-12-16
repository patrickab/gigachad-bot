# `src/backend/reverse_proxy.py`

Reverse-proxy plumbing shared by the Tailnet gates (LearnHarness, factory previews) and the Jupyter proxy route.

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/identity.py`](identity.py.md)
- [`src/lib/upstream.py`](../lib/upstream.py.md)

## Imported by

- [`src/backend/jupyter_service.py`](jupyter_service.py.md)
- [`src/backend/learnharness_gate.py`](learnharness_gate.py.md)
- [`src/backend/preview_gate.py`](preview_gate.py.md)
- [`src/backend/routes/jupyter.py`](routes/jupyter.py.md)
- [`src/backend/routes/pi.py`](routes/pi.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`relay_websocket`](#interface-relay_websocket) | function | ×4 | ×4 | Accept *websocket* with the subprotocol the open *upstream* chose, relay both ways until either side closes, close both. | `src/backend/reverse_proxy.py:57-77` |
| [`streaming_response`](#interface-streaming_response) | function | ×3 | ×3 | Relay the open streaming *upstream* answer, closed when the response is done. *drop* refuses more lowercase header… | `src/backend/reverse_proxy.py:80-89` |
| [`METHODS`](#interface-METHODS) | constant | ×2 | ×2 |  | `src/backend/reverse_proxy.py:26` |
| [`PROXIED_METHODS`](#interface-PROXIED_METHODS) | constant | ×2 | ×2 |  | `src/backend/reverse_proxy.py:27` |
| [`has_body`](#interface-has_body) | function | ×2 | ×2 | Whether the browser sent a request body, an empty one is not forwarded as a chunked stream. | `src/backend/reverse_proxy.py:30-32` |
| [`LOGIN_HEADER`](#interface-LOGIN_HEADER) | constant | ×1 | ×2 |  | `src/backend/reverse_proxy.py:25` |
| [`forward`](#interface-forward) | function | ×1 | ×1 | Stream *request* to `request.app.state.client` and its answer back, 502 naming *label* when the upstream does not… | `src/backend/reverse_proxy.py:107-117` |
| [`is_tailnet_host`](#interface-is_tailnet_host) | function | ×1 | ×1 | Whether Tailscale Serve vouched for a login holding the host capability. | `src/backend/reverse_proxy.py:35-37` |

<a id="interface-relay_websocket"></a>

**`relay_websocket`** · `src/backend/reverse_proxy.py:57-77` · function · ×4 files · ×4 uses

```python
async def relay_websocket(websocket: WebSocket, upstream: ClientConnection) -> None
```

Accept *websocket* with the subprotocol the open *upstream* chose, relay both ways until either side closes, close both.

<a id="interface-streaming_response"></a>

**`streaming_response`** · `src/backend/reverse_proxy.py:80-89` · function · ×3 files · ×3 uses

```python
def streaming_response(upstream: httpx.Response, drop: Callable[[str], bool] | None = None) -> StreamingResponse
```

Relay the open streaming *upstream* answer, closed when the response is done. *drop* refuses more lowercase header names.

<a id="interface-METHODS"></a>

**`METHODS`** · `src/backend/reverse_proxy.py:26` · constant · ×2 files · ×2 uses

```python
METHODS
```

<a id="interface-PROXIED_METHODS"></a>

**`PROXIED_METHODS`** · `src/backend/reverse_proxy.py:27` · constant · ×2 files · ×2 uses

```python
PROXIED_METHODS
```

<a id="interface-has_body"></a>

**`has_body`** · `src/backend/reverse_proxy.py:30-32` · function · ×2 files · ×2 uses

```python
def has_body(request: Request) -> bool
```

Whether the browser sent a request body, an empty one is not forwarded as a chunked stream.

<a id="interface-LOGIN_HEADER"></a>

**`LOGIN_HEADER`** · `src/backend/reverse_proxy.py:25` · constant · ×1 files · ×2 uses

```python
LOGIN_HEADER
```

<a id="interface-forward"></a>

**`forward`** · `src/backend/reverse_proxy.py:107-117` · function · ×1 files · ×1 uses

```python
async def forward(request: Request, label: str) -> Response
```

Stream *request* to `request.app.state.client` and its answer back, 502 naming *label* when the upstream does not answer.

<a id="interface-is_tailnet_host"></a>

**`is_tailnet_host`** · `src/backend/reverse_proxy.py:35-37` · function · ×1 files · ×1 uses

```python
def is_tailnet_host(request: Request) -> bool
```

Whether Tailscale Serve vouched for a login holding the host capability.
