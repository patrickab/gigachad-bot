"""What the backend stores of a page's performance records, read from the recorder's files.

The app is the route alone: the login is the development one of a localhost request.
"""

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import perf as perf_routes
from lib.foundation import perf

SENDING_TRACE = "sending-request_01"
PAGE_TRACE = "interaction_01"
RECORD = {"age_ms": 0, "area": "browser.interaction", "name": "open_session.first"}
# The raw file keeps milliseconds only.
ROUNDING = timedelta(milliseconds=1)

ReadRecords = Callable[[], list[perf.PerfRecord]]


@pytest.fixture
def record_as(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[perf.Instance], ReadRecords]]:
    """Record into a folder of the test; reading stops the recorder, which writes everything."""
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(tmp_path))

    def read() -> list[perf.PerfRecord]:
        perf.stop_recording()
        return [json.loads(line) for file in tmp_path.glob("raw/*/*.jsonl") for line in file.read_text().splitlines()]

    def start(instance: perf.Instance) -> ReadRecords:
        perf.start_recording("backend", instance)
        return read

    yield start
    perf.stop_recording()


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(perf_routes.router)
    app.dependency_overrides[get_request_identity] = lambda: RequestIdentity(None, "alice", None)  # ty: ignore[invalid-argument-type]
    return TestClient(app, raise_server_exceptions=False)


def post(client: TestClient, records: list[dict], is_agent: bool = False) -> int:
    body = json.dumps({"is_agent": is_agent, "records": records})  # not `json=`, which refuses NaN
    headers = {"Content-Type": "application/json", "X-Trace-Id": SENDING_TRACE}
    return client.post("/api/perf/records", content=body, headers=headers).status_code


def test_a_batch_is_written_as_the_page_measured_it(
    client: TestClient, record_as: Callable[[perf.Instance], ReadRecords]
) -> None:
    read_records = record_as("dev")
    measured = {
        **RECORD,
        "age_ms": 60_000,
        "ms": 312.4,
        "bytes": 10,
        "count": 3,
        "trace": PAGE_TRACE,
        "detail": {"surface": "session", "size": "1000+", "requests": 2, "request_ms": 1.5, "is_cached": True},
    }
    sent_at = datetime.now(UTC)

    with perf.action(SENDING_TRACE):
        assert post(client, [measured, RECORD]) == 204

    first, second = read_records()
    ended_at = datetime.fromisoformat(first["at"])
    age = timedelta(milliseconds=measured["age_ms"])
    assert sent_at - age - ROUNDING <= ended_at <= datetime.now(UTC) - age
    written = {key: first.get(key) for key in measured if key != "age_ms"}
    assert written == {key: value for key, value in measured.items() if key != "age_ms"}
    assert "trace" not in second


@pytest.mark.parametrize(
    ("instance", "is_agent", "recorded_as"),
    [("dev", False, "dev"), ("production", True, "agent"), ("dev", True, "agent"), ("preview", True, "preview")],
)
def test_an_agents_browser_has_an_instance_of_its_own_outside_a_preview(
    client: TestClient,
    record_as: Callable[[perf.Instance], ReadRecords],
    instance: perf.Instance,
    is_agent: bool,
    recorded_as: str,
) -> None:
    read_records = record_as(instance)

    assert post(client, [RECORD], is_agent) == 204

    assert [entry["instance"] for entry in read_records()] == [recorded_as]


@pytest.mark.parametrize(
    "broken",
    [
        {"name": "open my file"},
        {"name": "notes/todo"},
        {"name": "a" * 65},
        {"name": "send\n"},
        {"area": "browser.other"},
        {"area": "http.request"},
        {"detail": {"my key": 1}},
        {"detail": {"path/to": 1}},
        {"detail": {"a" * 33: 1}},
        {"detail": {"script": "my script"}},
        {"detail": {"script": "/home/alice"}},
        {"detail": {"script": "a" * 81}},
        {"detail": {"script": None}},
        {"detail": {"script": ["a"]}},
        {"detail": {"blocking_ms": float("nan")}},
        {"detail": {f"key_{index}": index for index in range(17)}},
        {"ms": float("inf")},
        {"ms": "12"},
        {"bytes": 2**63},
        {"trace": "not a trace"},
        {"age_ms": -1},
        {"age_ms": 24 * 60 * 60 * 1000 + 1},
        {"note": "text"},
    ],
    ids=str,
)
def test_a_batch_with_one_broken_record_is_refused_whole(
    client: TestClient, record_as: Callable[[perf.Instance], ReadRecords], broken: dict
) -> None:
    read_records = record_as("dev")

    assert post(client, [RECORD, {**RECORD, **broken}]) == 422

    assert read_records() == []


def test_more_than_200_records_are_refused(
    client: TestClient, record_as: Callable[[perf.Instance], ReadRecords]
) -> None:
    read_records = record_as("dev")

    assert post(client, [RECORD] * 201) == 422

    assert read_records() == []
