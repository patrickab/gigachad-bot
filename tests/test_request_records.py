import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
import gzip
import json
from pathlib import Path
import time

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
import pytest

from backend import request_records, server
from backend.http_plumbing import TransferMiddleware
from backend.request_records import RequestRecordsMiddleware
from lib.foundation import perf
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

SENT_TRACE = "browser-trace_01"
MODEL_SECONDS = 0.2

ReadRecords = Callable[[], list[perf.PerfRecord]]

items = APIRouter()


@items.get("/{item_id}")
async def get_item(item_id: str) -> dict[str, str]:
    if item_id == "missing":
        raise HTTPException(404)
    if item_id == "broken":
        raise RuntimeError("broken")
    return {"text": "a" * 5000}


@items.put("/{item_id}")
async def put_item(item_id: str, request: Request) -> dict[str, int]:
    return {"size": len(await request.body())}


@items.get("/{item_id}/trace")
async def get_trace(item_id: str) -> str | None:
    return await asyncio.to_thread(perf.current_trace)


@items.get("/{item_id}/answer")
async def get_answer(item_id: str) -> str:
    async def ask_model() -> None:
        with perf.model_wait("model.completion", "some-model"):
            await asyncio.sleep(MODEL_SECONDS)

    await asyncio.gather(*(ask_model() for _ in range(int(item_id))))
    return "answer"


@items.get("/{item_id}/events")
async def get_events(item_id: str, request: Request) -> Response:
    async def events() -> AsyncIterator[bytes]:
        yield b"data: first\n\n"
        # Resumed only after the first event was sent
        request.app.state.records_at_first_byte.extend(request.app.state.read_records())
        yield b"data: second\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@items.get("/{item_id}/answer-stream")
async def get_answer_stream(item_id: str) -> Response:
    async def events() -> AsyncIterator[bytes]:
        with perf.model_wait("model.completion", "some-model"):
            await asyncio.sleep(MODEL_SECONDS)
            yield b"data: first\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@items.websocket("/{item_id}/ws")
async def item_socket(websocket: WebSocket, item_id: str) -> None:
    await websocket.accept()
    await websocket.send_json({"type": "changed", "path": "/home/alice"})
    await websocket.send_json({"path": "ü", "type": "changed"})
    await websocket.send_json({"type": "a sentence alice wrote"})
    await websocket.send_json({"content": {"type": "secret"}})
    await websocket.send_text('my note: {"type":"secret"}')
    await websocket.send_bytes(b"12345")
    await websocket.close()


@items.websocket("/{item_id}/ws-type-last")
async def type_last_socket(websocket: WebSocket, item_id: str) -> None:
    await websocket.accept()
    await websocket.send_json({"data": "a", "type": "small"})
    await websocket.send_json({"data": "a" * request_records.MAX_PARSED_MESSAGE_CHARACTERS, "type": "large"})
    await websocket.close()


@pytest.fixture
def read_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ReadRecords]:
    """Record into a folder of the test, and stop to read what was recorded."""
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(tmp_path))
    perf.start_recording("backend", "preview")

    def read() -> list[perf.PerfRecord]:
        perf.stop_recording()
        return [json.loads(line) for file in tmp_path.glob("raw/*/*.jsonl") for line in file.read_text().splitlines()]

    yield read
    perf.stop_recording()


@pytest.fixture
def records_at_first_byte() -> list[perf.PerfRecord]:
    """What was recorded when an event stream had sent its first event."""
    return []


@pytest.fixture
def client(read_records: ReadRecords, records_at_first_byte: list[perf.PerfRecord]) -> TestClient:
    app = FastAPI()
    app.include_router(items, prefix="/api/items")
    app.add_middleware(TransferMiddleware)
    app.add_middleware(RequestRecordsMiddleware)
    app.state.read_records = read_records
    app.state.records_at_first_byte = records_at_first_byte
    return TestClient(app, raise_server_exceptions=False)


def request_record(records: list[perf.PerfRecord]) -> perf.PerfRecord:
    [found] = [entry for entry in records if entry["area"] == "http.request"]
    return found


def test_the_name_is_the_route_template(client: TestClient, read_records: ReadRecords) -> None:
    client.get("/api/items/alice?query=secret")
    client.get("/nowhere/alice")

    records = read_records()

    assert [entry["name"] for entry in records] == ["GET /api/items/{item_id}", "GET (no route)"]
    assert "alice" not in json.dumps(records)
    assert "secret" not in json.dumps(records)


def test_a_compressed_request_keeps_its_route(client: TestClient, read_records: ReadRecords) -> None:
    client.put("/api/items/alice", content=gzip.compress(b"body"), headers={"Content-Encoding": "gzip"})

    assert request_record(read_records())["name"] == "PUT /api/items/{item_id}"


@pytest.mark.parametrize(
    ("item", "headers", "outcome", "status"),
    [
        ("alice", {}, "ok", 200),
        ("alice", {"If-None-Match": "*"}, "not_modified", 304),
        ("missing", {}, "refused", 404),
        ("broken", {}, "error", 500),
    ],
)
def test_the_outcome_follows_the_status(
    client: TestClient, read_records: ReadRecords, item: str, headers: dict[str, str], outcome: str, status: int
) -> None:
    assert client.get(f"/api/items/{item}", headers=headers).status_code == status

    entry = request_record(read_records())

    assert (entry["outcome"], entry.get("detail")) == (outcome, {"status": status})


def test_bytes_are_those_after_compression(client: TestClient, read_records: ReadRecords) -> None:
    answer = client.get("/api/items/alice", headers={"Accept-Encoding": "gzip"})

    sent_bytes = int(answer.headers["Content-Length"])
    assert sent_bytes < len(answer.content)
    assert request_record(read_records()).get("bytes") == sent_bytes


def test_a_sent_trace_is_used_recorded_and_answered(client: TestClient, read_records: ReadRecords) -> None:
    answer = client.get("/api/items/alice/trace", headers={"X-Trace-Id": SENT_TRACE})

    assert answer.json() == SENT_TRACE
    assert answer.headers["X-Trace-Id"] == SENT_TRACE
    assert request_record(read_records()).get("trace") == SENT_TRACE


@pytest.mark.parametrize("headers", [{}, {"X-Trace-Id": "not a trace"}], ids=["none", "invalid"])
def test_a_missing_or_invalid_trace_is_replaced(
    client: TestClient, read_records: ReadRecords, headers: dict[str, str]
) -> None:
    answer = client.get("/api/items/alice/trace", headers=headers)

    trace = answer.headers["X-Trace-Id"]
    assert trace not in headers.values()
    assert answer.json() == trace
    assert request_record(read_records()).get("trace") == trace


@pytest.mark.parametrize(
    ("instance", "page", "recorded_as", "page_detail"),
    [
        (
            "dev",
            "user;phone;session;10-99",
            "dev",
            {"cause": "user", "device": "phone", "surface": "session", "size": "10-99"},
        ),
        ("dev", "background;app;plans;-", "dev", {"cause": "background", "device": "app", "surface": "plans"}),
        (
            "production",
            "user;desktop;chat;1000+;agent",
            "agent",
            {"cause": "user", "device": "desktop", "surface": "chat", "size": "1000+"},
        ),
        ("dev", "user;desktop;my secret note;-;agent", "dev", {}),
        ("dev", "user;desktop;chat", "dev", {}),
    ],
    ids=["sized", "unsized", "agent", "unknown surface", "part missing"],
)
def test_a_well_formed_page_header_describes_the_request(
    client: TestClient,
    read_records: ReadRecords,
    instance: perf.Instance,
    page: str,
    recorded_as: str,
    page_detail: dict[str, str],
) -> None:
    perf.stop_recording()
    perf.start_recording("backend", instance)

    assert client.get("/api/items/alice", headers={"X-Page": page}).status_code == 200

    entry = request_record(read_records())
    assert (entry["instance"], entry.get("detail")) == (recorded_as, {"status": 200, **page_detail})


@pytest.mark.parametrize("parallel_waits", [1, 2])
def test_model_time_is_not_in_ms(client: TestClient, read_records: ReadRecords, parallel_waits: int) -> None:
    client.get(f"/api/items/{parallel_waits}/answer")

    assert 0 <= request_record(read_records()).get("ms", -1) < MODEL_SECONDS * 1000


def test_an_event_stream_is_recorded_at_its_first_byte(
    client: TestClient, read_records: ReadRecords, records_at_first_byte: list[perf.PerfRecord]
) -> None:
    assert "second" in client.get("/api/items/alice/events").text

    entry = request_record(records_at_first_byte)
    assert (entry["name"], entry.get("detail")) == ("GET /api/items/{item_id}/events", {"status": 200, "stream": True})
    assert "bytes" not in entry
    assert len(read_records()) == 1


def test_a_model_still_running_at_the_first_byte_is_not_in_ms(client: TestClient, read_records: ReadRecords) -> None:
    client.get("/api/items/alice/answer-stream")

    assert 0 <= request_record(read_records()).get("ms", -1) < MODEL_SECONDS * 1000


def test_socket_messages_are_summed_per_type(client: TestClient, read_records: ReadRecords) -> None:
    received_bytes = 0
    with client.websocket_connect("/api/items/alice/ws") as socket:
        for _ in range(2):
            received_bytes += len(socket.receive_text().encode())
        for _ in range(3):
            socket.receive_text()
        socket.receive_bytes()

    counts: dict[str, int] = {}
    sizes: dict[str, int] = {}
    for entry in read_records():  # two per name when the minute turned meanwhile
        counts[entry["name"]] = counts.get(entry["name"], 0) + entry.get("count", 1)
        sizes[entry["name"]] = sizes.get(entry["name"], 0) + entry.get("bytes", 0)

    route = "/api/items/{item_id}/ws"
    assert counts == {f"{route} changed": 2, f"{route} other": 3, f"{route} binary": 1}
    assert (sizes[f"{route} changed"], sizes[f"{route} binary"]) == (received_bytes, 5)


def test_a_type_that_does_not_lead_is_read_only_from_a_small_message(
    client: TestClient, read_records: ReadRecords
) -> None:
    with client.websocket_connect("/api/items/alice/ws-type-last") as socket:
        for _ in range(2):
            socket.receive_text()

    route = "/api/items/{item_id}/ws-type-last"
    assert {entry["name"] for entry in read_records()} == {f"{route} small", f"{route} other"}


def test_a_block_shorter_than_a_stall_shows_in_the_loop_sample(
    read_records: ReadRecords, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(request_records, "LOOP_SAMPLE_SECONDS", 0.1)
    block_seconds = 0.15

    async def block_the_watched_loop() -> None:
        watch = asyncio.create_task(request_records.watch_event_loop())
        await asyncio.sleep(0)  # the watch starts its first tick
        time.sleep(block_seconds)
        await asyncio.sleep(request_records.LOOP_TICK_SECONDS)  # the overdue tick ends first
        watch.cancel()

    asyncio.run(block_the_watched_loop())

    records = read_records()
    first_sample = next(entry for entry in records if entry["area"] == "sample.loop")
    detail = first_sample.get("detail", {})
    least_lag_ms = (block_seconds - request_records.LOOP_TICK_SECONDS) * 1000
    assert first_sample["name"] == "backend"
    assert detail["max_lag_ms"] >= least_lag_ms - 1  # timers may fire a clock step early
    assert detail["interval_ms"] >= block_seconds * 1000
    assert not [entry for entry in records if entry["area"] == "loop.stall"]


def test_the_backend_records_what_its_other_middlewares_refuse(read_records: ReadRecords) -> None:
    assert TestClient(server.app, base_url="http://unknown.example").get("/healthz").status_code == 403

    entry = request_record(read_records())

    assert (entry["name"], entry["outcome"]) == ("GET (no route)", "refused")
