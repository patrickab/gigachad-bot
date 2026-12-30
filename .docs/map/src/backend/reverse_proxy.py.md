# `src/backend/reverse_proxy.py`

Shared helpers for passing HTTP answers and WebSockets from another local server on to the browser.

Consumes:
- An upstream answer or WebSocket the caller has already opened
- The rule for which headers may be forwarded

Provides:
- Unbuffered relay of an HTTP answer, which closes the upstream when done
- Two-way WebSocket relay that ends and closes both sides when either closes
- Running several relays until the first ends or fails, then cancelling and awaiting the others

Invariants:
- Repeated headers such as several `set-cookie` stay separate, so raw headers are written instead of a mapping
- The browser's WebSocket is accepted only here, with the subprotocol the upstream chose: callers of the WebSocket relay must not accept it before

Facts:
- Access checks are the caller's job; nothing here checks who asks
- The preview gate forwards `OPTIONS`, the Jupyter proxy's method list leaves it out

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/lib/foundation/upstream.py`](../lib/foundation/upstream.py.md)

## Imported by

- [`src/backend/jupyter_service.py`](jupyter_service.py.md)
- [`src/backend/preview_gate.py`](preview_gate.py.md)
- [`src/backend/routes/jupyter.py`](routes/jupyter.py.md)
- [`src/backend/routes/neovim.py`](routes/neovim.py.md)
- [`src/backend/routes/terminal.py`](routes/terminal.py.md)
- [`src/backend/routes/threads.py`](routes/threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`relay_until_first_ends`](#interface-relay_until_first_ends) | function | ×3 | ×3 | Run *relays* until the first one ends or fails, then cancel the others and wait for all of them. | `src/backend/reverse_proxy.py:43-51` |
| [`relay_websocket`](#interface-relay_websocket) | function | ×3 | ×3 | Accept *websocket* and relay both ways until either side closes, then close both. | `src/backend/reverse_proxy.py:54-65` |
| [`streaming_response`](#interface-streaming_response) | function | ×3 | ×4 | Relay the open *upstream* answer unbuffered, without the headers whose lowercase name *drop* refuses. | `src/backend/reverse_proxy.py:68-77` |
| [`PROXIED_METHODS`](#interface-PROXIED_METHODS) | constant | ×2 | ×2 |  | `src/backend/reverse_proxy.py:19` |
| [`has_body`](#interface-has_body) | function | ×2 | ×2 |  | `src/backend/reverse_proxy.py:22-23` |
| [`LOGIN_HEADER`](#interface-LOGIN_HEADER) | constant | ×1 | ×2 |  | `src/backend/reverse_proxy.py:17` |
| [`METHODS`](#interface-METHODS) | constant | ×1 | ×1 |  | `src/backend/reverse_proxy.py:18` |

<a id="interface-relay_until_first_ends"></a>

**`relay_until_first_ends`** · `src/backend/reverse_proxy.py:43-51` · function · ×3 files · ×3 uses

```python
async def relay_until_first_ends(*relays: Coroutine[None, None, None] | asyncio.Task[None]) -> None
```

Run *relays* until the first one ends or fails, then cancel the others and wait for all of them.

<a id="interface-relay_websocket"></a>

**`relay_websocket`** · `src/backend/reverse_proxy.py:54-65` · function · ×3 files · ×3 uses

```python
async def relay_websocket(websocket: WebSocket, upstream: ClientConnection) -> None
```

Accept *websocket* and relay both ways until either side closes, then close both.

<a id="interface-streaming_response"></a>

**`streaming_response`** · `src/backend/reverse_proxy.py:68-77` · function · ×3 files · ×4 uses

```python
def streaming_response(upstream: httpx.Response, drop: Callable[[str], bool] | None = None) -> StreamingResponse
```

Relay the open *upstream* answer unbuffered, without the headers whose lowercase name *drop* refuses.

<a id="interface-PROXIED_METHODS"></a>

**`PROXIED_METHODS`** · `src/backend/reverse_proxy.py:19` · constant · ×2 files · ×2 uses

```python
PROXIED_METHODS
```

<a id="interface-has_body"></a>

**`has_body`** · `src/backend/reverse_proxy.py:22-23` · function · ×2 files · ×2 uses

```python
def has_body(request: Request) -> bool
```

<a id="interface-LOGIN_HEADER"></a>

**`LOGIN_HEADER`** · `src/backend/reverse_proxy.py:17` · constant · ×1 files · ×2 uses

```python
LOGIN_HEADER
```

<a id="interface-METHODS"></a>

**`METHODS`** · `src/backend/reverse_proxy.py:18` · constant · ×1 files · ×1 uses

```python
METHODS
```
