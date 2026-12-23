# `src/backend/reverse_proxy.py`

Reverse-proxy plumbing shared by the factory preview gate and the Jupyter proxy route.

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/lib/upstream.py`](../lib/upstream.py.md)

## Imported by

- [`src/backend/jupyter_service.py`](jupyter_service.py.md)
- [`src/backend/preview_gate.py`](preview_gate.py.md)
- [`src/backend/routes/jupyter.py`](routes/jupyter.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`relay_websocket`](#interface-relay_websocket) | function | ×3 | ×3 | Accept *websocket* with the subprotocol the open *upstream* chose, relay both ways until either side closes, close both. | `src/backend/reverse_proxy.py:49-69` |
| [`streaming_response`](#interface-streaming_response) | function | ×3 | ×3 | Relay the open streaming *upstream* answer, closed when the response is done. *drop* refuses more lowercase header… | `src/backend/reverse_proxy.py:72-81` |
| [`PROXIED_METHODS`](#interface-PROXIED_METHODS) | constant | ×2 | ×2 |  | `src/backend/reverse_proxy.py:24` |
| [`has_body`](#interface-has_body) | function | ×2 | ×2 | Whether the browser sent a request body, an empty one is not forwarded as a chunked stream. | `src/backend/reverse_proxy.py:27-29` |
| [`LOGIN_HEADER`](#interface-LOGIN_HEADER) | constant | ×1 | ×2 |  | `src/backend/reverse_proxy.py:22` |
| [`METHODS`](#interface-METHODS) | constant | ×1 | ×1 |  | `src/backend/reverse_proxy.py:23` |

<a id="interface-relay_websocket"></a>

**`relay_websocket`** · `src/backend/reverse_proxy.py:49-69` · function · ×3 files · ×3 uses

```python
async def relay_websocket(websocket: WebSocket, upstream: ClientConnection) -> None
```

Accept *websocket* with the subprotocol the open *upstream* chose, relay both ways until either side closes, close both.

<a id="interface-streaming_response"></a>

**`streaming_response`** · `src/backend/reverse_proxy.py:72-81` · function · ×3 files · ×3 uses

```python
def streaming_response(upstream: httpx.Response, drop: Callable[[str], bool] | None = None) -> StreamingResponse
```

Relay the open streaming *upstream* answer, closed when the response is done. *drop* refuses more lowercase header names.

<a id="interface-PROXIED_METHODS"></a>

**`PROXIED_METHODS`** · `src/backend/reverse_proxy.py:24` · constant · ×2 files · ×2 uses

```python
PROXIED_METHODS
```

<a id="interface-has_body"></a>

**`has_body`** · `src/backend/reverse_proxy.py:27-29` · function · ×2 files · ×2 uses

```python
def has_body(request: Request) -> bool
```

Whether the browser sent a request body, an empty one is not forwarded as a chunked stream.

<a id="interface-LOGIN_HEADER"></a>

**`LOGIN_HEADER`** · `src/backend/reverse_proxy.py:22` · constant · ×1 files · ×2 uses

```python
LOGIN_HEADER
```

<a id="interface-METHODS"></a>

**`METHODS`** · `src/backend/reverse_proxy.py:23` · constant · ×1 files · ×1 uses

```python
METHODS
```
