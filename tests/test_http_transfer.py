import asyncio
from collections.abc import AsyncGenerator
import gzip
import json
import socket

from fastapi import FastAPI, Response, WebSocket
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
import httpx
import pytest
from starlette.types import Message, Receive, Scope, Send
import uvicorn
from websockets.asyncio.client import connect

from backend import http_plumbing
from backend.http_plumbing import TransferMiddleware, heartbeat, live_stream, widen_socket_compression

BIG = {"points": [[i * 0.123456789, i * 1.5] for i in range(2000)]}

app = FastAPI()
app.add_middleware(TransferMiddleware)


@app.get("/json")
def big_json() -> dict:
    return BIG


@app.post("/json")
def posted_json() -> dict:
    return BIG


@app.put("/echo")
def echo(body: dict) -> dict:
    return body


@app.get("/small")
def small_json() -> dict:
    return {"ok": True}


@app.get("/image")
def image() -> Response:
    return Response(b"\x89PNG" + b"\0" * 4096, media_type="image/png")


@app.get("/revisioned")
def revisioned() -> Response:
    return Response(json.dumps(BIG), media_type="application/json", headers={"ETag": 'W/"r1"'})


@app.get("/stream")
def stream() -> StreamingResponse:
    return StreamingResponse(iter([b"data: a\n\n", b"data: b\n\n"]), media_type="text/event-stream")


@app.get("/range")
def ranged() -> Response:
    return Response(b"x" * 4096, status_code=206, media_type="text/plain", headers={"Content-Range": "bytes 0-4095/9000"})


client = TestClient(app)


def test_unchanged_json_revalidates_to_an_empty_304():
    first = client.get("/json")
    assert first.json() == BIG
    assert first.headers["cache-control"] == "private, no-cache"

    reopened = client.get("/json", headers={"If-None-Match": first.headers["etag"]})
    assert (reopened.status_code, reopened.content, reopened.headers["etag"]) == (304, b"", first.headers["etag"])
    assert client.get("/json", headers={"If-None-Match": 'W/"stale"'}).status_code == 200


def test_json_is_gzipped_only_for_clients_that_accept_it():
    zipped = client.get("/json", headers={"Accept-Encoding": "gzip"})
    assert zipped.headers["content-encoding"] == "gzip"
    assert zipped.json() == BIG
    assert int(zipped.headers["content-length"]) < len(zipped.content) // 2

    plain = client.get("/json", headers={"Accept-Encoding": "identity"})
    assert "content-encoding" not in plain.headers
    assert plain.headers["etag"] == zipped.headers["etag"]


def test_json_goes_out_as_brotli_where_accepted():
    response = client.get("/json", headers={"Accept-Encoding": "gzip, deflate, br"})
    assert (response.headers["content-encoding"], response.json()) == ("br", BIG)
    refused = client.get("/json", headers={"Accept-Encoding": "gzip, br;q=0"})
    assert refused.headers["content-encoding"] == "gzip"


def test_a_routes_weak_etag_is_kept_on_its_gzipped_body():
    response = client.get("/revisioned", headers={"Accept-Encoding": "gzip"})
    assert (response.headers["etag"], response.headers["content-encoding"]) == ('W/"r1"', "gzip")
    assert response.json() == BIG


def test_non_get_responses_are_compressed_but_never_validated():
    posted = client.post("/json", headers={"Accept-Encoding": "gzip"})
    assert posted.headers["content-encoding"] == "gzip"
    assert "etag" not in posted.headers


def test_streams_and_ranges_pass_through_unchanged():
    streamed = client.get("/stream", headers={"Accept-Encoding": "gzip"})
    assert streamed.content == b"data: a\n\ndata: b\n\n"
    assert "content-encoding" not in streamed.headers

    ranged_response = client.get("/range", headers={"Accept-Encoding": "gzip"})
    assert (ranged_response.status_code, ranged_response.content) == (206, b"x" * 4096)
    assert "content-encoding" not in ranged_response.headers
    assert "etag" not in ranged_response.headers


def test_small_and_binary_responses_stay_uncompressed():
    for path in ("/small", "/image"):
        response = client.get(path, headers={"Accept-Encoding": "gzip"})
        assert "content-encoding" not in response.headers, path


async def test_streamed_json_chunks_are_forwarded_before_the_stream_ends():
    sent: list[Message] = []
    first_chunk = {"type": "http.response.body", "body": b'{"a": 1}\n', "more_body": True}

    async def streaming_app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send(first_chunk)
        assert sent == [sent[0], first_chunk], "the first chunk must reach the client before the next one is produced"
        await send({"type": "http.response.body", "body": b'{"b": 2}\n'})

    async def record(message: Message) -> None:
        sent.append(message)

    scope = {"type": "http", "method": "GET", "headers": [(b"accept-encoding", b"gzip")]}
    await TransferMiddleware(streaming_app)(scope, _no_request_body, record)

    assert [message.get("body") for message in sent[1:]] == [b'{"a": 1}\n', b'{"b": 2}\n']
    assert b"content-encoding" not in dict(sent[0]["headers"])


async def _no_request_body() -> Message:
    return {"type": "http.request", "body": b""}


def _gzip_put(payload: bytes) -> httpx.Response:
    return client.put("/echo", content=payload, headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})


def test_gzip_request_bodies_reach_the_route_inflated():
    assert _gzip_put(gzip.compress(json.dumps(BIG).encode())).json() == BIG
    assert client.put("/echo", json={"plain": True}).json() == {"plain": True}


def test_corrupt_or_oversized_gzip_request_bodies_are_refused(monkeypatch: pytest.MonkeyPatch):
    assert _gzip_put(b"not gzip").status_code == 400

    monkeypatch.setattr(http_plumbing, "_MAX_INFLATED_REQUEST_BYTES", 1024)
    assert _gzip_put(gzip.compress(b"[" + b"0," * 5000 + b"0]")).status_code == 413


async def test_an_idle_live_stream_sends_pings_a_page_can_hear(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(http_plumbing, "_HEARTBEAT_SECONDS", 0.01)
    has_pinged = asyncio.Event()
    bodies: list[bytes] = []

    async def events() -> AsyncGenerator[dict[str, str]]:
        await has_pinged.wait()
        yield {"event": "change", "data": "{}"}

    async def record(message: Message) -> None:
        if body := message.get("body"):
            bodies.append(body)
            has_pinged.set()

    async def stay_connected() -> Message:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    await live_stream(events())({"type": "http", "method": "GET", "headers": []}, stay_connected, record)

    assert bodies[0] == b"event: ping\r\ndata: {}\r\n\r\n"


async def test_a_socket_pings_during_the_block_and_keeps_its_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(http_plumbing, "_HEARTBEAT_SECONDS", 0.01)
    has_pinged = asyncio.Event()
    pings: list[str] = []

    async def connect_client() -> Message:
        return {"type": "websocket.connect"}

    async def record(message: Message) -> None:
        if message["type"] == "websocket.send":
            pings.append(message["text"])
            has_pinged.set()

    # Not a `TestClient`: its thread starts tasks on the server's loop at any moment, which would be counted
    websocket = WebSocket({"type": "websocket"}, connect_client, record)
    await websocket.accept()
    task_count = len(asyncio.all_tasks())
    with pytest.raises(LookupError):
        async with heartbeat(websocket):
            await has_pinged.wait()
            raise LookupError
    await asyncio.sleep(0)  # the cancelled ping ends in the next turn of the loop

    assert len(asyncio.all_tasks()) == task_count
    assert json.loads(pings[0]) == {"type": "ping"}


async def test_sockets_compress_against_the_full_window(monkeypatch: pytest.MonkeyPatch):
    module = http_plumbing.websockets_sansio_impl
    monkeypatch.setattr(module, "ServerPerMessageDeflateFactory", module.ServerPerMessageDeflateFactory)
    widen_socket_compression()
    socket_app = FastAPI()

    @socket_app.websocket("/ws")
    async def echo_socket(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_text(await websocket.receive_text())

    # The protocol `run-backend.sh` gets: uvicorn's own choice
    server = uvicorn.Server(uvicorn.Config(socket_app, log_level="warning"))
    with socket.create_server(("127.0.0.1", 0)) as listener:
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with connect(f"ws://127.0.0.1:{listener.getsockname()[1]}/ws") as connection:
                await connection.send("hello")
                assert await connection.recv() == "hello"
                assert connection.response is not None
                assert "server_max_window_bits=15" in connection.response.headers["Sec-WebSocket-Extensions"]
        finally:
            server.should_exit = True
            await serving
