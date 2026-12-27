"""What `perf.report --browser` concludes from the records of a page and of the servers behind it: `perf/browser_report.py`."""

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import random

import pytest

from perf import browser_report, report, store
from perf.browser_report import PARTS, ServerRecord, WaitSplit, split_wait

DAY = date(2026, 1, 8)
RANGE = ["--from", DAY.isoformat(), "--to", DAY.isoformat()]
NOON = datetime(2026, 1, 8, 12)


@pytest.fixture(autouse=True)
def perf_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(tmp_path / "perf"))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "agent"))


def write_record(area: str, name: str, *, end_ms: float = 0, process: str = "backend", **fields: object) -> None:
    """Write a record that ended `end_ms` after noon."""
    at = (NOON + timedelta(milliseconds=end_ms)).isoformat(timespec="milliseconds")
    record = {"at": f"{at}Z", "instance": "dev", "commit": "aaaaaaaaaaaa", "area": area, "name": name, "outcome": "ok"}
    path = store.raw_day_dir(DAY) / f"{process}-1-abcd.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write(json.dumps(record | fields) + "\n")


def served(
    area: str, start_ms: float, end_ms: float, *, process: str = "backend", ms: float | None = None, name: str = ""
) -> ServerRecord:
    return ServerRecord(area, f"{process}-1-abcd.jsonl", end_ms, end_ms - start_ms if ms is None else ms, name)


def total_of(split: WaitSplit) -> float:
    return sum(getattr(split, part) or 0 for part in PARTS)


SPLITS = {
    "nested work belongs to the innermost part": (
        (1000, 500, [
            served("http.request", 0, 400),
            served("child.git", 10, 60),
            served("engine.call", 100, 300, process="genai-host"),
            served("pi.call", 120, 280, process="pi-service"),
        ]),
        WaitSplit(page=500, network=100, backend=200, engine=200, model=0),
    ),
    "parallel requests count once": (
        (1000, 400, [served("http.request", 0, 300), served("http.request", 100, 350), served("http.request", 100, 200)]),
        WaitSplit(page=600, network=50, backend=350, engine=0, model=0),
    ),
    "a request that outlasts the paint": (
        (300, 200, [served("http.request", 0, 5000), served("engine.call", 50, 4000, process="genai-host")]),
        WaitSplit(page=100, network=0, backend=50, engine=150, model=0),
    ),
    "a request sent after the paint": (
        (1000, 100, [served("http.request", 0, 80), served("http.request", 3000, 3050)]),
        WaitSplit(page=900, network=20, backend=80, engine=0, model=0),
    ),
    "model time outside every request": (
        (1000, 100, [
            served("http.request", 0, 60),
            served("session", 60, 100, process="pi-service"),
            served("model.session", 100, 900, process="pi-service"),
        ]),
        WaitSplit(page=60, network=40, backend=60, engine=40, model=800),
    ),
    "a model that answers on after the paint": (
        (1000, 100, [served("http.request", 0, 60), served("model.session", 60, 9000, process="pi-service")]),
        WaitSplit(page=0, network=40, backend=60, engine=0, model=900),
    ),
    # The request took 500 ms, 400 of them for the model, and records only the other 100.
    "model time inside a request, which leaves it out": (
        (600, 520, [served("http.request", 0, 500, ms=100), served("model.completion", 50, 450)]),
        WaitSplit(page=80, network=20, backend=100, engine=0, model=400),
    ),
    "a stream recorded while its model still answers": (
        (600, 520, [served("http.request", 0, 500, ms=50), served("model.completion", 50, 7000)]),
        WaitSplit(page=0, network=20, backend=50, engine=0, model=530),
    ),
    "the browser tells no request time": (
        (1000, None, [served("http.request", 0, 300)]),
        WaitSplit(page=700, network=None, backend=300, engine=0, model=0),
    ),
    "a process woken behind the answer": (
        (1000, 200, [
            served("http.request", 0, 100),
            served("engine.call", 80, 900, process="genai-host", name="commands"),
            served("pi.call", 90, 890, process="pi-service", name="commands"),
            served("session", 90, 500, process="pi-service", name="process_spawn"),
            served("session", 500, 880, process="pi-service", name="agent_ready"),
        ]),
        WaitSplit(page=800, network=100, backend=100, engine=0, model=0),
    ),
    "a commands call a request waited for": (
        (1000, 200, [
            served("http.request", 0, 150),
            served("engine.call", 20, 120, process="genai-host", name="commands"),
            served("pi.call", 30, 110, process="pi-service", name="commands"),
        ]),
        WaitSplit(page=800, network=50, backend=50, engine=100, model=0),
    ),
    "no request at all": ((80, 0, []), WaitSplit(page=80, network=0, backend=0, engine=0, model=0)),
}


@pytest.mark.parametrize(("wait", "expected"), SPLITS.values(), ids=SPLITS)
def test_a_wait_is_split_among_the_parts(wait, expected) -> None:
    split = split_wait(*wait)

    assert split == expected
    assert total_of(split) == wait[0]


def test_the_parts_add_up_whatever_was_recorded() -> None:
    chance = random.Random(0)
    areas = ["http.request", "child.git", "engine.call", "session", "model.completion", "model.session"]
    for _ in range(2000):
        records = [
            ServerRecord(
                chance.choice(areas),
                chance.choice(["backend-1-a.jsonl", "pi-service-1-a.jsonl"]),
                end_ms=chance.uniform(0, 3000),
                ms=chance.choice([0, chance.uniform(0, 2000)]),
            )
            for _ in range(chance.randrange(8))
        ]
        ms = chance.uniform(0, 2000)
        split = split_wait(ms, chance.choice([None, 0, chance.uniform(0, 2500)]), records)

        assert min(getattr(split, part) or 0 for part in PARTS) >= 0
        assert total_of(split) == pytest.approx(ms)


@pytest.mark.parametrize("clock_error_hours", [-5, 0, 5])
def test_a_wrong_clock_of_the_browser_changes_no_part(clock_error_hours) -> None:
    write_record("http.request", "route", end_ms=300, ms=300, trace="trace-of-click")
    write_record("http.request", "route", end_ms=300, ms=300, trace="another-trace")
    write_record(
        "browser.interaction", "open_session.first", end_ms=500 + clock_error_hours * 3_600_000, ms=500, trace="trace-of-click",
        detail={"request_ms": 350},
    )  # fmt: skip
    records = store.scan_records(DAY, DAY)

    splits = browser_report.split_interactions(records.filter(area="browser.interaction"), records)

    assert splits.rows(named=True) == [
        {"name": "open_session.first", "ms": 500, "page": 150, "network": 50, "backend": 300, "engine": 0, "model": 0}
    ]


def test_traffic_is_counted_per_route_minute_and_cause() -> None:
    minute_ms = 60_000
    for end_ms, detail in ((0, {"cause": "user"}), (1, {"cause": "background"}), (2, {"cause": "background"}), (3, {})):
        write_record("http.request", "GET /a", end_ms=end_ms, bytes=10, detail=detail)
    write_record("http.request", "GET /a", end_ms=minute_ms, bytes=10, detail={"cause": "background"})
    write_record("http.request", "GET /b", bytes=5, detail={"cause": "user"})
    write_record("browser.socket", "delta", bytes=700, count=30, detail={"cause": "background"})

    traffic = browser_report.count_traffic(store.scan_records(DAY, DAY))

    counted = {
        (row["name"], row["minute"].minute, row["cause"]): (row["events"], row["bytes"]) for row in traffic.iter_rows(named=True)
    }
    assert counted == {
        ("GET /a", 0, "user"): (1, 10),
        ("GET /a", 0, "background"): (2, 20),
        ("GET /a", 0, "unmarked"): (1, 10),
        ("GET /a", 1, "background"): (1, 10),
        ("GET /b", 0, "user"): (1, 5),
        ("delta", 0, "background"): (30, 700),
    }


def write_sample_day() -> None:
    """Write some of everything the page measures, with more names than a table shows."""
    for index in range(20):
        trace = f"trace-{index:08}"
        end_ms = index * 60_000
        size = "10-99" if index % 2 else "100-999"
        name = "open_session" if index < 6 else f"open_{index}"
        detail = {"surface": "session", "device": "desktop", "size": size, "requests": 2, "request_ms": 300 + index}
        write_record("browser.interaction", f"{name}.first", end_ms=end_ms, ms=500 + 10 * index, trace=trace, detail=detail)
        write_record("http.request", f"GET /{index}", end_ms=end_ms, ms=250, bytes=9000, trace=trace, detail={"cause": "user"})
        write_record("engine.call", "getThread", end_ms=end_ms - 20, ms=100, trace=trace, process="genai-host")
        write_record("http.request", "GET /poll", end_ms=end_ms, ms=2, bytes=90, detail={"cause": "background"})

        surface = {"surface": f"surface-{index}", "device": "desktop"}
        script = {"script": "main.js", "function": f"render{index}", "blocking_ms": 40 + index}
        write_record("browser.long_frame", surface["surface"], end_ms=end_ms, ms=90 + index, detail=surface | script)
        write_record("browser.frames", "stream", end_ms=end_ms, ms=1000, detail=surface | {"frames": 45, "dropped": 15})
        write_record("browser.frames", "scroll", end_ms=end_ms, ms=1000, detail=surface | {"frames": 60, "dropped": 0})
        inputs = surface | {"input_delay_ms": 30, "processing_ms": 80}
        write_record("browser.slow_input", "keydown", end_ms=end_ms, ms=120 + index, detail=inputs)
        write_record("browser.socket", f"type_{index}", end_ms=end_ms, bytes=5000, count=12, detail={"cause": "background"})
        age = {"dom_nodes": 4000 + 100 * index, "page_age_minutes": 40 * index}
        write_record("browser.memory", "page", end_ms=end_ms, bytes=90_000_000 + index, detail=surface | age)


def test_the_report_answers_every_question_in_about_60_lines(capsys) -> None:
    write_sample_day()

    report.main([*RANGE, "--browser"])

    text = capsys.readouterr().out
    _, waits, routes, sockets, smoothness, inputs, memory = text.split("\n\n")
    [session_line] = [line for line in waits.splitlines() if line.startswith("open_session.first")]
    assert "+-p95" in waits.splitlines()[0]
    assert "10-99: 550 ms" in session_line
    assert routes.splitlines()[1].split() == ["GET", "/poll", "20", "0.00", "1.00", "0.00", "1", "90", "B", "1.8", "kB"]
    assert sockets.splitlines()[1].split()[:5] == ["type_0", "12", "0.00", "0.60", "0.00"]
    assert "25%" in smoothness and "main.js render19 109 ms" in smoothness
    assert "keydown" in inputs
    assert [line.split("  ")[0] for line in memory.strip().splitlines()[1:]] == [
        "under 30 min", "30 min to 2 h", "2 to 8 h", "over 8 h",
    ]  # fmt: skip
    assert len(text.splitlines()) <= 62


def test_requests_while_no_page_is_open_are_left_out(capsys) -> None:
    write_record("http.request", "GET /a", bytes=1, detail={"cause": "user"})
    write_record("http.request", "GET /health", end_ms=1, bytes=1)
    write_record("http.request", "GET /health", end_ms=600_000, bytes=1)

    report.main([*RANGE, "--browser", "--name", "GET /health"])

    text = capsys.readouterr().out
    assert "minutes with a page open: 1" in text
    assert text.splitlines()[-1].split()[:6] == ["GET", "/health", "1", "0.00", "0.00", "1.00"]


def test_nothing_measured_is_said_in_words(capsys) -> None:
    write_record("http.request", "GET /a", ms=1, bytes=1)

    report.main([*RANGE, "--browser"])

    assert "No performance records of the browser" in capsys.readouterr().out
