"""What the routes share of HTTP: error mapping, event streams, content policy, caching and compression."""

import asyncio
import base64
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine, Iterable, Iterator
from contextlib import aclosing, asynccontextmanager, contextmanager
import gzip
import hashlib
import json
import re
from typing import Any
import zlib

import brotli
from fastapi import HTTPException, Request, Response, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from sse_starlette.event import ServerSentEvent
from sse_starlette.sse import EventSourceResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from starlette.websockets import WebSocketDisconnect, WebSocketState
from uvicorn.protocols.websockets import websockets_sansio_impl
from websockets.extensions.permessage_deflate import ServerPerMessageDeflateFactory

from lib.model_access import completions

# `(exceptions, status, detail)`: a `None` detail stands for the exception's own message, a dict holds `code` and `message`
Rule = tuple[type[Exception] | tuple[type[Exception], ...], int, str | dict[str, str] | None]

_DATA_URI_RE = re.compile(r"data:image/\w+;base64,(.+)")


@contextmanager
def http_errors(*rules: Rule) -> Iterator[None]:
    """Turn an exception into the `HTTPException` of the first rule that names it; others pass through."""
    try:
        yield
    except Exception as exc:
        for kinds, status, detail in rules:
            if isinstance(exc, kinds):
                raise HTTPException(status_code=status, detail=str(exc) if detail is None else detail) from exc
        raise


class UnquotedRoute(APIRoute):
    """Refuses a malformed request without FastAPI's echo of what was sent.

    For requests that hold a secret, or a value the echo cannot write as JSON, such as NaN.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[None, None, Response]]:
        handle = super().get_route_handler()

        async def handle_unquoted(request: Request) -> Response:
            try:
                return await handle(request)
            except RequestValidationError:
                raise HTTPException(status_code=422, detail="The request does not have the expected fields") from None

        return handle_unquoted


def decode_image(base64_data: str | None) -> bytes | None:
    """Decode a raw or `data:image/...;base64,` string to bytes."""
    if not base64_data:
        return None
    match = _DATA_URI_RE.match(base64_data)
    if match:
        return base64.b64decode(match.group(1))
    return base64.b64decode(base64_data)


# A page that got one of these drops the connection once it is silent for three of them (`streams/connection.ts`)
_HEARTBEAT_SECONDS = 15
_HEARTBEAT_TYPE = "ping"
_SSE_HEADERS = {
    # Some reverse proxies would hold a small stream back until it ends
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no",
}


def _sse(events: AsyncGenerator[tuple[str, str], None]) -> EventSourceResponse:
    """Stream `(event, data)` pairs, then `done`, or `error` when they fail. A client that leaves closes *events*."""

    async def event_stream() -> AsyncIterator[dict[str, str]]:
        try:
            async with aclosing(events):
                async for event, data in events:
                    yield {"event": event, "data": data}
            yield {"event": "done", "data": ""}
        except Exception as e:  # noqa: BLE001 - a failed turn must reach the UI as an error event
            yield {"event": "error", "data": str(e)}

    return EventSourceResponse(event_stream(), headers=_SSE_HEADERS)


def stream_completion(model: str, messages: list[dict[str, Any]], **kwargs: Any) -> EventSourceResponse:  # noqa: ANN401 - completion options
    """Stream a completion: `token` events with raw text, one `usage` event, then `done` or `error`."""

    async def events() -> AsyncGenerator[tuple[str, str], None]:
        async with aclosing(completions.stream_text(model, messages, **kwargs)) as chunks:
            async for chunk in chunks:
                yield ("usage", json.dumps(chunk)) if isinstance(chunk, dict) else ("token", chunk)

    return _sse(events())


def sse_tool_event_stream(events: AsyncGenerator[tuple[str, Any], None]) -> EventSourceResponse:
    """Stream the named events of a tool loop: text stays raw, other data becomes JSON."""

    async def tagged() -> AsyncGenerator[tuple[str, str], None]:
        async with aclosing(events):
            async for name, data in events:
                yield name, data if isinstance(data, str) else json.dumps(data)

    return _sse(tagged())


def live_stream(events: AsyncIterator[dict[str, str]]) -> EventSourceResponse:
    """Serve long-lived SSE events with a regular `ping` event, which keeps proxies from closing an idle connection."""

    def ping() -> ServerSentEvent:
        # The library's own ping is a comment, and a browser drops an event without data: a page would see neither
        return ServerSentEvent(event=_HEARTBEAT_TYPE, data="{}")

    return EventSourceResponse(events, ping=_HEARTBEAT_SECONDS, ping_message_factory=ping)


@asynccontextmanager
async def heartbeat(websocket: WebSocket) -> AsyncIterator[None]:
    """Send `{"type": "ping"}` regularly on the accepted *websocket* during the block, also beside other senders."""

    async def ping() -> None:
        while True:
            await asyncio.sleep(_HEARTBEAT_SECONDS)
            if websocket.application_state is not WebSocketState.CONNECTED:
                return
            try:
                await websocket.send_json({"type": _HEARTBEAT_TYPE})
            except WebSocketDisconnect:
                return

    pinging = asyncio.create_task(ping())
    try:
        yield
    finally:
        pinging.cancel()


# The browser may keep the answer but asks on every use whether it changed
REVALIDATE = "private, no-cache"
_TRANSFER_TYPES = ("application/json", "application/vnd.plotly.v1+json", "text/")
_COMPRESS_MIN_BYTES = 1024
# Fast settings: bodies are compressed for each answer, and higher ones cost far more time than they save bytes
_GZIP_LEVEL = 1
_BROTLI_QUALITY = 5
_OFF_LOOP_BYTES = 256 * 1024
# A few KB of gzip can expand without limit
_MAX_INFLATED_REQUEST_BYTES = 512 * 1024 * 1024


def etag_matches(if_none_match: str | None, etag: str) -> bool:
    """Whether an `If-None-Match` header lists *etag*, weak and strong tags alike."""
    if if_none_match is None:
        return False
    tags = {tag.strip().removeprefix("W/") for tag in if_none_match.split(",")}
    return "*" in tags or etag.removeprefix("W/") in tags


def not_modified(request: Request, etag: str, cache_control: str = REVALIDATE) -> Response | None:
    """A 304 answer when the client already holds *etag*, else None."""
    if not etag_matches(request.headers.get("if-none-match"), etag):
        return None
    return Response(status_code=304, headers={"ETag": etag, "Cache-Control": cache_control})


def content_policy(mime: str) -> dict[str, str]:
    """Headers that keep a user's file from running script on the API's origin."""
    # Browsers show no PDF in a sandboxed document, and their viewer runs apart from the page
    return {} if mime == "application/pdf" else {"Content-Security-Policy": "sandbox"}


def _is_transfer_optimizable(status: int, headers: Headers) -> bool:
    """Whether the answer is successful JSON or text without a strong ETag or an encoding of its own."""
    content_type = headers.get("content-type", "")
    return (
        status == 200
        and content_type.startswith(_TRANSFER_TYPES)
        and not content_type.startswith("text/event-stream")
        # A route's weak ETag stands for any encoding of the body, a strong one names its exact bytes
        and headers.get("etag", "W/").startswith("W/")
        and "content-encoding" not in headers
    )


async def _off_loop_if_large[T](function: Callable[[bytes], T], body: bytes) -> T:
    """*function* of *body*, computed in a thread when a large body would hold up the event loop."""
    if len(body) < _OFF_LOOP_BYTES:
        return function(body)
    return await asyncio.to_thread(function, body)


def _body_etag(body: bytes) -> str:
    return f'W/"{hashlib.blake2b(body, digest_size=16).hexdigest()}"'


def _gzip(body: bytes) -> bytes:
    return gzip.compress(body, _GZIP_LEVEL, mtime=0)


def _brotli(body: bytes) -> bytes:
    return brotli.compress(body, quality=_BROTLI_QUALITY)


# In order of preference
_ENCODERS = {"br": _brotli, "gzip": _gzip}


def accepted_encoding(request_headers: Headers, available: Iterable[str]) -> str | None:
    """The first of the *available* encodings that the request accepts."""
    accepted = set()
    for offer in request_headers.get("accept-encoding", "").lower().split(","):
        name, _, weight = offer.partition(";")
        if not re.fullmatch(r"\s*q\s*=\s*0(\.0*)?\s*", weight):
            accepted.add(name.strip())
    return next((encoding for encoding in available if encoding in accepted), None)


def _inflating(receive: Receive) -> Receive:
    """*receive* with its gzip request body inflated: 400 for a corrupt one, 413 past `_MAX_INFLATED_REQUEST_BYTES`."""
    inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
    inflated = 0

    async def receive_inflated() -> Message:
        nonlocal inflated
        message = await receive()
        if message["type"] != "http.request":
            return message
        try:
            body = inflater.decompress(message.get("body", b""), _MAX_INFLATED_REQUEST_BYTES - inflated + 1)
            if not message.get("more_body", False):
                body += inflater.flush()
        except zlib.error as exc:
            raise HTTPException(400, "Invalid gzip request body") from exc
        inflated += len(body)
        if inflated > _MAX_INFLATED_REQUEST_BYTES or inflater.unconsumed_tail:
            raise HTTPException(413, "Request body too large")
        return {**message, "body": body}

    return receive_inflated


class TransferMiddleware:
    """Inflates gzip request bodies, and answers whole JSON and text bodies compressed and, for GET, with an ETag or a 304.

    Streams, ranges and answers with a strong ETag or an encoding of their own pass unchanged.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_headers = Headers(scope=scope)
        if request_headers.get("content-encoding") == "gzip":
            stripped = (b"content-encoding", b"content-length")
            scope = {**scope, "headers": [(name, value) for name, value in scope["headers"] if name not in stripped]}
            receive = _inflating(receive)
        deferred_start: Message | None = None

        async def send_optimized(message: Message) -> None:
            nonlocal deferred_start
            start = message["type"] == "http.response.start"
            if start and _is_transfer_optimizable(message["status"], Headers(raw=message["headers"])):
                deferred_start = message
                return
            if deferred_start is None or message["type"] != "http.response.body":
                await send(message)
                return
            start, deferred_start = deferred_start, None
            if message.get("more_body", False):
                await send(start)
                await send(message)
                return
            await self._send_whole(scope["method"], request_headers, start, message.get("body", b""), send)

        await self.app(scope, receive, send_optimized)

    @staticmethod
    async def _send_whole(method: str, request_headers: Headers, start: Message, body: bytes, send: Send) -> None:
        headers = MutableHeaders(raw=start["headers"])
        headers.add_vary_header("Accept-Encoding")
        if method == "GET":
            etag = headers.get("etag") or await _off_loop_if_large(_body_etag, body)
            headers["ETag"] = etag
            headers.setdefault("Cache-Control", REVALIDATE)
            if etag_matches(request_headers.get("if-none-match"), etag):
                del headers["Content-Length"]
                del headers["Content-Type"]
                await send({**start, "status": 304})
                await send({"type": "http.response.body", "body": b""})
                return
        encoding = accepted_encoding(request_headers, _ENCODERS) if len(body) >= _COMPRESS_MIN_BYTES else None
        if encoding is not None:
            body = await _off_loop_if_large(_ENCODERS[encoding], body)
            headers["Content-Encoding"] = encoding
            headers["Content-Length"] = str(len(body))
        await send(start)
        await send({"type": "http.response.body", "body": body})


def _wide_deflate(
    *,
    server_max_window_bits: int,  # noqa: ARG001 - replaced here
    client_max_window_bits: int,
    compress_settings: dict[str, int],
) -> ServerPerMessageDeflateFactory:
    return ServerPerMessageDeflateFactory(
        server_max_window_bits=zlib.MAX_WBITS, client_max_window_bits=client_max_window_bits, compress_settings=compress_settings
    )


def widen_socket_compression() -> None:
    """Let WebSockets compress against the last 32 KB they sent, since thread updates repeat their whole text."""
    # uvicorn fixes 4 KB and has no option for it
    websockets_sansio_impl.ServerPerMessageDeflateFactory = _wide_deflate  # ty: ignore[invalid-assignment]
