"""Reading performance records from raw lines and compacted days (`perf/store.py`)."""

from datetime import UTC, date, datetime
import json
from pathlib import Path

import polars as pl
import pytest

from perf import store

FIRST_DAY = date(2026, 1, 1)
SECOND_DAY = date(2026, 1, 2)
THIRD_DAY = date(2026, 1, 3)


@pytest.fixture(autouse=True)
def perf_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(tmp_path))
    return tmp_path


def raw_line(name: str, day: date, **fields: object) -> str:
    record = {
        "at": f"{day}T10:00:00.123Z",
        "instance": "dev",
        "commit": "abc",
        "area": "http.request",
        "name": name,
        "outcome": "ok",
    }
    return json.dumps(record | fields) + "\n"


def write_raw(day: date, file_name: str, text: str | bytes) -> None:
    path = store.raw_day_dir(day) / file_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text if isinstance(text, bytes) else text.encode())


def write_parquet(path: Path, frame: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


def compact(day: date) -> None:
    """Store a day as Parquet and leave its raw files in place."""
    write_parquet(store.day_records_path(day), store.scan_raw_day(day).collect())


def names(start: date, end: date) -> list[str]:
    return sorted(store.scan_records(start, end).collect()["name"])


def test_compacted_days_and_raw_lines_read_as_one_frame() -> None:
    write_raw(FIRST_DAY, "backend-1-a.jsonl", raw_line("compacted", FIRST_DAY, ms=1.5))
    compact(FIRST_DAY)
    (store.raw_day_dir(FIRST_DAY) / "backend-1-a.jsonl").unlink()
    # The same process file name on another day is another file.
    write_raw(SECOND_DAY, "backend-1-a.jsonl", raw_line("raw", SECOND_DAY, bytes=7, count=2, detail={"status": 200}))

    records = store.scan_records(FIRST_DAY, SECOND_DAY).collect().sort("date")

    assert records.schema == store.RECORD_SCHEMA
    assert records.select("name", "ms", "bytes", "count", "detail", "date", "source").rows() == [
        ("compacted", 1.5, None, 1, None, FIRST_DAY, "backend-1-a.jsonl"),
        ("raw", None, 7, 2, '{"status":200}', SECOND_DAY, "backend-1-a.jsonl"),
    ]
    assert records["at"][0] == datetime(2026, 1, 1, 10, 0, 0, 123000, tzinfo=UTC)


def test_only_the_asked_dates_are_opened() -> None:
    write_raw(SECOND_DAY, "backend-1-a.jsonl", raw_line("asked", SECOND_DAY))
    for unasked_day in (FIRST_DAY, THIRD_DAY):
        unreadable = store.day_records_path(unasked_day)
        unreadable.parent.mkdir(parents=True)
        unreadable.write_text("not parquet")
        write_raw(unasked_day, "backend-1-a.jsonl", raw_line("unasked", unasked_day))

    assert names(SECOND_DAY, SECOND_DAY) == ["asked"]


@pytest.mark.parametrize(
    "cut_line",
    [b'{"at":"2026-01-01T10:00:00.123Z","area":"search","name":"li', b'{"name":"\xc3'],
    ids=["inside a text", "inside a character"],
)
def test_a_cut_off_last_line_is_skipped_and_counted(cut_line: bytes) -> None:
    write_raw(FIRST_DAY, "backend-1-a.jsonl", raw_line("whole", FIRST_DAY).encode() + cut_line)

    assert names(FIRST_DAY, FIRST_DAY) == ["whole"]
    assert store.count_broken_lines(FIRST_DAY, SECOND_DAY) == 1


def test_an_older_parquet_file_without_newer_columns_still_reads() -> None:
    write_raw(FIRST_DAY, "backend-1-a.jsonl", raw_line("old", FIRST_DAY, trace="12345678"))
    write_raw(SECOND_DAY, "backend-2-b.jsonl", raw_line("new", SECOND_DAY, trace="12345678", count=3))
    older_records = store.scan_raw_day(FIRST_DAY).drop("trace", "count").collect()
    write_parquet(store.day_records_path(FIRST_DAY), older_records)
    compact(SECOND_DAY)

    records = store.scan_records(FIRST_DAY, SECOND_DAY).collect().sort("date")

    assert records.select("name", "trace", "count").rows() == [("old", None, 1), ("new", "12345678", 3)]


def test_a_raw_file_already_compacted_counts_once() -> None:
    write_raw(FIRST_DAY, "backend-1-a.jsonl", raw_line("compacted", FIRST_DAY))
    compact(FIRST_DAY)
    write_raw(FIRST_DAY, "backend-2-b.jsonl", raw_line("late", FIRST_DAY))

    assert names(FIRST_DAY, FIRST_DAY) == ["compacted", "late"]


def test_no_data_gives_empty_frames_with_all_columns() -> None:
    records = store.scan_records(FIRST_DAY, SECOND_DAY).collect()
    summary = store.scan_summary(FIRST_DAY, SECOND_DAY).collect()

    assert (records.height, records.schema) == (0, store.RECORD_SCHEMA)
    assert (summary.height, summary.schema) == (0, store.SUMMARY_SCHEMA)
    assert store.raw_days() == []
    assert store.count_broken_lines(FIRST_DAY, SECOND_DAY) == 0


def test_summary_joins_stored_days_with_days_summarized_now() -> None:
    stored_lines = "".join(raw_line("stored", FIRST_DAY, ms=ms, bytes=10) for ms in range(1, 101))
    write_raw(FIRST_DAY, "backend-1-a.jsonl", stored_lines)
    stored_summary = store.summarize(store.scan_records(FIRST_DAY, FIRST_DAY)).collect()
    write_parquet(store.day_summary_path(FIRST_DAY), stored_summary)
    # Once summarized, a day no longer needs its records.
    (store.raw_day_dir(FIRST_DAY) / "backend-1-a.jsonl").unlink()
    write_raw(SECOND_DAY, "backend-1-a.jsonl", raw_line("fresh", SECOND_DAY, bytes=5, count=4))

    summary = store.scan_summary(FIRST_DAY, SECOND_DAY).collect().sort("date")

    assert summary.schema == store.SUMMARY_SCHEMA
    figures = summary.select("date", "name", "count", "p95", "bytes", "total_ms").rows()
    assert figures == [
        (FIRST_DAY, "stored", 100, 95.0, 1000, 5050.0),
        (SECOND_DAY, "fresh", 4, None, 5, None),
    ]
    assert store.raw_days() == [SECOND_DAY]


def test_a_sum_without_any_value_is_null_and_a_real_zero_stays() -> None:
    lines = raw_line("zero", FIRST_DAY, ms=0, bytes=0) + raw_line("without", FIRST_DAY)
    write_raw(FIRST_DAY, "backend-1-a.jsonl", lines)

    summary = store.scan_summary(FIRST_DAY, FIRST_DAY).collect()

    assert summary.select("name", "bytes", "total_ms").rows() == [("without", None, None), ("zero", 0, 0.0)]


def test_a_stored_total_of_records_without_a_time_is_read_as_null() -> None:
    write_raw(FIRST_DAY, "backend-1-a.jsonl", raw_line("zero", FIRST_DAY, ms=0) + raw_line("without", FIRST_DAY))
    older_summary = store.summarize(store.scan_records(FIRST_DAY, FIRST_DAY)).collect()
    write_parquet(store.day_summary_path(FIRST_DAY), older_summary.with_columns(total_ms=pl.lit(0.0)))

    summary = store.scan_summary(FIRST_DAY, FIRST_DAY).collect()

    assert summary.select("name", "total_ms").rows() == [("without", None), ("zero", 0.0)]
