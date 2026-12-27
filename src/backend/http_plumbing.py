"""HTTP plumbing shared by the routes: error mapping, SSE, image decoding, content policy, response and socket compression."""

import asyncio
import base64
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine, Iterable, Iterator
from contextlib import aclosing, contextmanager
import gzip
import hashlib
import json
import re
from typing import Any
import zlib

import brotli
from fastapi import HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from sse_starlette.sse import EventSourceResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from uvicorn.protocols.websockets import websockets_sansio_impl
from websockets.extensions.permessage_deflate import ServerPerMessageDeflateFactory

from lib.model_access import completions

# `(exception or exceptions, status, detail)`, a `None` detail uses `str(exc)`.
Rule = tuple[type[Exception] | tuple[type[Exception], ...], int, str | None]

_DATA_URI_RE = re.compile(r"data:image/\w+;base64,(.+)")


@contextmanager
def http_errors(*rules: Rule) -> Iterator[None]:
    """Re-raise as `HTTPException` per the first matching `(exception, status, detail)` rule, a `None` detail uses `str(exc)`."""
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


_HEARTBEAT_SECONDS = 15
_SSE_HEADERS = {
    # Some reverse proxies otherwise buffer a small SSE response until the model
    # finishes. Vision providers commonly have larger first-token gaps, exposing
    # that buffering as an apparently non-streaming reply.
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no",
}


def _sse(events: AsyncGenerator[tuple[str, str], None]) -> EventSourceResponse:
    """Forward `(event, data)` pairs, then `done`, or an `error` event when the stream fails.

    A client that leaves closes *events*, which ends the model call and the tool behind them.
    """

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
    """Stream a completion as SSE: text becomes `token` events, the usage dict a `usage` event, a failure an `error` event."""

    async def events() -> AsyncGenerator[tuple[str, str], None]:
        async with aclosing(completions.stream_text(model, messages, **kwargs)) as chunks:
            async for chunk in chunks:
                yield ("usage", json.dumps(chunk)) if isinstance(chunk, dict) else ("token", chunk)

    return _sse(events())


def sse_tool_event_stream(events: AsyncGenerator[tuple[str, Any], None]) -> EventSourceResponse:
    """Forward a tool-loop event stream. `token` data stays raw text, everything else is JSON."""

    async def tagged() -> AsyncGenerator[tuple[str, str], None]:
        async with aclosing(events):
            async for name, data in events:
                yield name, data if isinstance(data, str) else json.dumps(data)

    return _sse(tagged())


def live_stream(events: AsyncIterator[dict[str, str]]) -> EventSourceResponse:
    """Serve long-lived SSE events, pinging idle connections so proxies keep them open."""
    return EventSourceResponse(events, ping=_HEARTBEAT_SECONDS)


# Cacheable per browser, but revalidated on every use, so a change shows on the next request.
REVALIDATE = "private, no-cache"
_TRANSFER_TYPES = ("application/json", "application/vnd.plotly.v1+json", "text/")
_COMPRESS_MIN_BYTES = 1024
# Level 1: the 3.5 MB ink canvas compresses to 1.38 MB in 48 ms, level 6 only reaches 1.20 MB in 173 ms.
_GZIP_LEVEL = 1
# Quality 5: a 4.2 MB thread compresses to 0.65 MB in 61 ms, gzip level 1 only reaches 1.66 MB in 45 ms.
_BROTLI_QUALITY = 5
_OFF_LOOP_BYTES = 256 * 1024
# Bounds what a gzip request body may inflate to, a few KB of zeros would otherwise expand without limit.
_MAX_INFLATED_REQUEST_BYTES = 512 * 1024 * 1024


def etag_matches(if_none_match: str | None, etag: str) -> bool:
    """Whether an ``If-None-Match`` header lists *etag* (weak comparison)."""
    if if_none_match is None:
        return False
    tags = {tag.strip().removeprefix("W/") for tag in if_none_match.split(",")}
    return "*" in tags or etag.removeprefix("W/") in tags


def not_modified(request: Request, etag: str, cache_control: str = REVALIDATE) -> Response | None:
    """A 304 carrying *etag* and *cache_control* when `If-None-Match` lists *etag* (weak comparison), else None."""
    if not etag_matches(request.headers.get("if-none-match"), etag):
        return None
    return Response(status_code=304, headers={"ETag": etag, "Cache-Control": cache_control})


def content_policy(mime: str) -> dict[str, str]:
    """User bytes render on the API origin, so they are sandboxed: HTML or SVG among them cannot run script there.

    PDFs stay unsandboxed: browsers refuse to show them in a sandboxed document, and their viewer runs apart from the page.
    """
    return {} if mime == "application/pdf" else {"Content-Security-Policy": "sandbox"}


def _is_transfer_optimizable(status: int, headers: Headers) -> bool:
    """Whole 200 JSON/text bodies the route left without its own validator or encoding."""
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
    """Hash or compress small bodies inline, large ones in a thread so the event loop keeps serving streams."""
    if len(body) < _OFF_LOOP_BYTES:
        return function(body)
    return await asyncio.to_thread(function, body)


def _body_etag(body: bytes) -> str:
    return f'W/"{hashlib.blake2b(body, digest_size=16).hexdigest()}"'


def _gzip(body: bytes) -> bytes:
    return gzip.compress(body, _GZIP_LEVEL, mtime=0)


def _brotli(body: bytes) -> bytes:
    return brotli.compress(body, quality=_BROTLI_QUALITY)


# The first one a client accepts is used. Browsers offer brotli only over HTTPS and on localhost.
_ENCODERS = {"br": _brotli, "gzip": _gzip}


def accepted_encoding(request_headers: Headers, available: Iterable[str]) -> str | None:
    """The first of the *available* encodings the request's `Accept-Encoding` names without refusing it (`q=0`)."""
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
    """Inflate gzip request bodies, validate and compress whole JSON/text responses.

    - ``Content-Encoding: gzip`` request bodies (large JSON the frontend sends, e.g. chat saves) reach routes inflated
    - GET: the route's weak ETag, else one of the body, plus ``private, no-cache``, a matching ``If-None-Match`` gets 304 without it
    - Brotli, else gzip, when the client accepts it and the body has at least ``_COMPRESS_MIN_BYTES``
    - Streamed bodies (SSE, proxies, files), ranges and responses with their own strong ETag or encoding pass through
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
    server_max_window_bits: int,  # noqa: ARG001 - uvicorn's 4 KB, replaced here
    client_max_window_bits: int,
    compress_settings: dict[str, int],
) -> ServerPerMessageDeflateFactory:
    """uvicorn's socket compression with the full 32 KB window for what the server sends."""
    return ServerPerMessageDeflateFactory(
        server_max_window_bits=15, client_max_window_bits=client_max_window_bits, compress_settings=compress_settings
    )


def widen_socket_compression() -> None:
    """Let every WebSocket compress against the last 32 KB it sent instead of uvicorn's fixed 4 KB.

    A streamed thread item repeats its whole text in every update, which a 4 KB window misses once the item is longer:
    the frames of real sessions shrink by a third. uvicorn has no option for it, hence the replaced name in its module;
    `tests/test_http_transfer.py` checks the negotiated window, so an uvicorn that moves it fails there.
    """
    websockets_sansio_impl.ServerPerMessageDeflateFactory = _wide_deflate  # ty: ignore[invalid-assignment]
