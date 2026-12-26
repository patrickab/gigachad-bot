"""Reverse-proxy plumbing shared by the factory preview gate and the Jupyter proxy route.

- `streaming_response` relays an upstream answer unbuffered, hop-by-hop fields dropped (`lib.foundation.upstream.forwardable_headers`)
- `METHODS` is the gate's route methods, `LOGIN_HEADER` the login Tailscale Serve vouches for
- `relay_websocket` joins a browser WebSocket to an upstream one the caller opened
"""

import asyncio
from collections.abc import Callable
import contextlib

import httpx
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import StreamingResponse
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed

from lib.foundation.upstream import forwardable_headers

LOGIN_HEADER = "tailscale-user-login"
METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
PROXIED_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"]


def has_body(request: Request) -> bool:
    """Whether the browser sent a request body, an empty one is not forwarded as a chunked stream."""
    return "transfer-encoding" in request.headers or request.headers.get("content-length", "0") != "0"


async def _browser_to_upstream(websocket: WebSocket, upstream: ClientConnection) -> None:
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            return
        data = message.get("bytes")
        await upstream.send(data if data is not None else message.get("text") or "")


async def _upstream_to_browser(websocket: WebSocket, upstream: ClientConnection) -> None:
    async for message in upstream:
        if isinstance(message, bytes):
            await websocket.send_bytes(message)
        else:
            await websocket.send_text(message)


async def relay_websocket(websocket: WebSocket, upstream: ClientConnection) -> None:
    """Accept *websocket* with the subprotocol the open *upstream* chose, relay both ways until either side closes, close both."""
    try:
        await websocket.accept(subprotocol=upstream.subprotocol)
        relays = [
            asyncio.create_task(_browser_to_upstream(websocket, upstream)),
            asyncio.create_task(_upstream_to_browser(websocket, upstream)),
        ]
        try:
            await asyncio.wait(relays, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for relay in relays:
                relay.cancel()
            await asyncio.gather(*relays, return_exceptions=True)
    except (WebSocketDisconnect, ConnectionClosed, RuntimeError):
        pass
    finally:
        await upstream.close()
        if websocket.client_state == WebSocketState.CONNECTED:
            with contextlib.suppress(RuntimeError):
                await websocket.close()


def streaming_response(upstream: httpx.Response, drop: Callable[[str], bool] | None = None) -> StreamingResponse:
    """Relay the open streaming *upstream* answer, closed when the response is done. *drop* refuses more lowercase header names."""
    response = StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code, background=BackgroundTask(upstream.aclose))
    # Raw headers keep repeated fields (several `set-cookie`) that a mapping would merge.
    response.raw_headers = [
        (name.lower().encode("latin-1"), value.encode("latin-1"))
        for name, value in forwardable_headers(upstream.headers.multi_items())
        if drop is None or not drop(name.lower())
    ]
    return response
