import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from lib.foundation import perf
from perf import recorder
from tests.shell import REPOSITORY

RECORDING_PROCESS = """
import os
from lib.foundation import perf

perf.start_recording("backend")
assert "GIGACHAD_PERF_INSTANCE" not in os.environ
with perf.action("trace-of-browser"), perf.measure("child.git", "status", detail={"files": 2}) as detail:
    detail["is_clean"] = True
for size in (10, 5):
    perf.tally("ws.sent", "/ws chat", size)
perf.record("search", "scan")
"""
RECORD_CASES = json.loads((REPOSITORY / "perf" / "record-cases.json").read_text())


@pytest.fixture
def perf_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    directory = tmp_path / "perf"
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(directory))
    yield directory
    perf.stop_recording()


def written_records(directory: Path) -> list[dict]:
    lines = [line for path in directory.glob("raw/*/*.jsonl") for line in path.read_text().splitlines()]
    return [json.loads(line) for line in lines]


@pytest.mark.parametrize("instance", [None, "staging"])
def test_without_a_known_instance_nothing_is_recorded(perf_dir, monkeypatch, instance) -> None:
    if instance:
        monkeypatch.setenv("GIGACHAD_PERF_INSTANCE", instance)

    perf.start_recording("backend")
    with perf.measure("child.git", "status"):
        measured_code_ran = True
    perf.stop_recording()

    assert measured_code_ran
    assert "GIGACHAD_PERF_INSTANCE" not in os.environ
    assert not perf_dir.exists()


def test_the_variable_is_taken_from_the_environment_also_beside_an_argument(perf_dir, monkeypatch) -> None:
    monkeypatch.setenv("GIGACHAD_PERF_INSTANCE", "production")

    perf.start_recording("bench", "dev")
    perf.record("bench.search", "list")
    perf.stop_recording()

    assert "GIGACHAD_PERF_INSTANCE" not in os.environ
    assert [record["instance"] for record in written_records(perf_dir)] == ["dev"]


def test_a_record_carries_the_commit_of_the_checkout_given(perf_dir, tmp_path) -> None:
    checkout = tmp_path / "measured"
    git = ["git", "-C", str(checkout), "-c", "user.name=test", "-c", "user.email=test@example.org"]
    subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
    subprocess.run([*git, "commit", "--quiet", "--allow-empty", "--message", "measured"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout

    perf.start_recording("bench", "dev", checkout)
    perf.record("bench.search", "list")
    perf.stop_recording()

    assert [record["commit"] for record in written_records(perf_dir)] == [head[:12]]


def test_a_process_leaves_its_records_as_whole_lines_in_its_own_file_of_the_day(tmp_path) -> None:
    environment = {
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(REPOSITORY / "src"),
        "GIGACHAD_PERF_DIR": str(tmp_path),
        "GIGACHAD_PERF_INSTANCE": "preview",
    }
    start_day = datetime.now(UTC).date().isoformat()
    # The process does not stop the recording itself: its exit writes the rest.
    process = subprocess.Popen([sys.executable, "-c", RECORDING_PROCESS], cwd=tmp_path, env=environment)
    assert process.wait(timeout=30) == 0

    [file] = tmp_path.glob("raw/*/*")
    assert file.parent.name in {start_day, datetime.now(UTC).date().isoformat()}
    assert re.fullmatch(rf"backend-{process.pid}-\w+\.jsonl", file.name)
    assert file.read_bytes().endswith(b"\n")

    records = {record["area"]: record for record in written_records(tmp_path)}
    for record in records.values():
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", record.pop("at"))
        assert re.fullmatch(r"[0-9a-f]{12}|unknown", record.pop("commit"))
        assert record.pop("instance") == "preview"
    assert records["child.git"].pop("ms") >= 0
    assert records == {
        "child.git": {
            "area": "child.git",
            "name": "status",
            "outcome": "ok",
            "trace": "trace-of-browser",
            "detail": {"files": 2, "is_clean": True},
        },
        "search": {"area": "search", "name": "scan", "outcome": "ok"},
        "ws.sent": {"area": "ws.sent", "name": "/ws chat", "outcome": "ok", "bytes": 15, "count": 2},
    }


@pytest.mark.parametrize("case", RECORD_CASES, ids=[case["name"] for case in RECORD_CASES])
def test_an_event_is_written_as_the_line_of_its_case(perf_dir, case) -> None:
    event = case["event"] | {"at": datetime.fromisoformat(case["event"]["at"])}

    perf.start_recording("backend", "dev")
    perf.record(**event)
    perf.stop_recording()

    [line] = written_records(perf_dir)
    del line["commit"]
    assert line == case["line"]


def test_a_detail_changed_after_the_call_is_recorded_as_it_was_passed(perf_dir, monkeypatch) -> None:
    monkeypatch.setattr(recorder, "FLUSH_INTERVAL_SECONDS", 3600)
    detail = {"files": 1, "names": ["first"]}

    perf.start_recording("backend", "dev")
    perf.record("search", "scan", detail=detail)
    detail["files"] = 2
    detail["names"].append("second")
    perf.stop_recording()

    assert [record["detail"] for record in written_records(perf_dir)] == [{"files": 1, "names": ["first"]}]


def test_an_unwritable_folder_never_raises(tmp_path, monkeypatch, caplog) -> None:
    blocking_file = tmp_path / "file"
    blocking_file.touch()
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(blocking_file))

    with caplog.at_level(logging.WARNING):
        perf.start_recording("backend", "dev")
        perf.record("search", "scan")
        perf.stop_recording()

    assert caplog.records


def test_a_full_buffer_drops_what_does_not_fit(perf_dir, monkeypatch, caplog) -> None:
    monkeypatch.setattr(recorder, "MAX_BUFFERED_RECORDS", 2)
    monkeypatch.setattr(recorder, "FLUSH_INTERVAL_SECONDS", 3600)

    perf.start_recording("backend", "dev")
    for number in range(5):
        perf.record("search", "scan", count=number + 2)
    perf.stop_recording()

    assert [record["count"] for record in written_records(perf_dir)] == [2, 3]
    assert caplog.records


def test_a_value_json_does_not_know_costs_only_its_own_record(perf_dir) -> None:
    perf.start_recording("backend", "dev")
    perf.record("search", "scan", ms=float("nan"))
    perf.record("search", "parse", ms=1.23456)
    perf.stop_recording()

    assert [(record["name"], record["ms"]) for record in written_records(perf_dir)] == [("parse", 1.235)]


def test_an_exception_goes_on_and_is_the_outcome(perf_dir) -> None:
    perf.start_recording("backend", "dev")
    for name, exception in {"fails": ValueError, "is cancelled": asyncio.CancelledError}.items():
        with pytest.raises(exception), perf.measure("child.git", name):
            raise exception
    perf.stop_recording()

    outcomes = {record["name"]: record["outcome"] for record in written_records(perf_dir)}
    assert outcomes == {"fails": "error", "is cancelled": "cancelled"}


def test_the_model_time_of_an_action_is_the_sum_of_its_waits(perf_dir) -> None:
    perf.start_recording("backend", "dev")
    with perf.action(None) as action:
        for _ in range(2):
            with perf.model_wait("model.completion", "a-model"):
                pass
    perf.stop_recording()

    waits = [record["ms"] for record in written_records(perf_dir)]
    assert len(waits) == 2
    assert action.model_ms > 0
    assert action.model_ms == pytest.approx(sum(waits), abs=1)


def test_the_model_time_read_during_a_wait_holds_the_time_so_far(monkeypatch: pytest.MonkeyPatch) -> None:
    clock_seconds = 0.0
    monkeypatch.setattr(recorder, "perf_counter", lambda: clock_seconds)

    with perf.action(None) as action:
        with perf.model_wait("model.completion", "a-model"):
            clock_seconds = 1.0
            with perf.model_wait("model.completion", "a-model"):
                clock_seconds = 3.0
                assert action.model_ms == 3000 + 2000
            clock_seconds = 4.0
        clock_seconds = 10.0
        assert action.model_ms == 4000 + 2000


async def test_the_trace_is_seen_in_a_thread_and_ends_with_its_action() -> None:
    with perf.action("trace-of-browser"):
        assert await asyncio.to_thread(perf.current_trace) == "trace-of-browser"
    assert perf.current_trace() is None


@pytest.mark.parametrize("trace", [None, "short", "a trace with spaces", "x" * 65, "trace-with-newline\n"])
def test_an_action_without_a_valid_trace_gets_a_new_one(trace) -> None:
    with perf.action(trace) as action:
        assert re.fullmatch(r"[0-9a-f]{16}", action.trace)
        assert perf.current_trace() == action.trace
