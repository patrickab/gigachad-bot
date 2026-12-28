"""Relays HTTP answers and WebSockets between the browser and a server behind the backend."""

import asyncio
from collections.abc import Callable, Coroutine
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


async def relay_until_first_ends(*relays: Coroutine[None, None, None] | asyncio.Task[None]) -> None:
    """Run *relays* until the first one ends or fails, then cancel the others and wait for all of them."""
    tasks = [asyncio.ensure_future(relay) for relay in relays]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def relay_websocket(websocket: WebSocket, upstream: ClientConnection) -> None:
    """Accept *websocket* and relay both ways until either side closes, then close both."""
    try:
        await websocket.accept(subprotocol=upstream.subprotocol)
        await relay_until_first_ends(_browser_to_upstream(websocket, upstream), _upstream_to_browser(websocket, upstream))
    except (WebSocketDisconnect, ConnectionClosed, RuntimeError):
        pass
    finally:
        await upstream.close()
        if websocket.client_state == WebSocketState.CONNECTED:
            with contextlib.suppress(RuntimeError):
                await websocket.close()


def streaming_response(upstream: httpx.Response, drop: Callable[[str], bool] | None = None) -> StreamingResponse:
    """Relay the open *upstream* answer unbuffered, without the headers whose lowercase name *drop* refuses."""
    response = StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code, background=BackgroundTask(upstream.aclose))
    # Raw headers keep repeated fields, such as `set-cookie`
    response.raw_headers = [
        (name.lower().encode("latin-1"), value.encode("latin-1"))
        for name, value in forwardable_headers(upstream.headers.multi_items())
        if drop is None or not drop(name.lower())
    ]
    return response
