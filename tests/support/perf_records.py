"""The folder of a test's performance records: reading what was recorded there and planting records in it."""

from collections.abc import Iterator
from datetime import date
import json
from pathlib import Path

import pytest

from lib.foundation import perf
from perf import store


@pytest.fixture(name="perf_dir")
def perf_dir_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point this process and its children at a records folder of the test, and end a recording with the test."""
    directory = tmp_path / "perf"
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(directory))
    yield directory
    perf.stop_recording()


def stop_and_read_records(directory: Path) -> list[perf.PerfRecord]:
    """Stop this process's recording, which writes everything, and parse all raw lines in *directory*."""
    perf.stop_recording()
    return [json.loads(line) for path in directory.glob("raw/*/*.jsonl") for line in path.read_text().splitlines()]


def record_line(at: str, name: str, **fields: object) -> str:
    """A raw line of a dev HTTP request at the UTC time *at*, like `2026-01-08T10:00:00.000`; *fields* override."""
    record = {
        "at": f"{at}Z",
        "instance": "dev",
        "commit": "aaaaaaaaaaaa",
        "area": "http.request",
        "name": name,
        "outcome": "ok",
    }
    return json.dumps(record | fields) + "\n"


def write_raw(day: date, file_name: str, text: str | bytes) -> Path:
    """Append *text* to a raw file of *day* and return the file."""
    path = store.raw_day_dir(day) / file_name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as file:
        file.write(text if isinstance(text, bytes) else text.encode())
    return path


def plant_record(at: str, name: str, *, process: str = "backend", **fields: object) -> None:
    """Write the record of `record_line` into the file a *process* has on the day of *at*."""
    write_raw(date.fromisoformat(at[:10]), f"{process}-1-abcd.jsonl", record_line(at, name, **fields))
