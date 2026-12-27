"""Compacting raw performance records into Parquet days and limiting the kept detail (`perf/compact.py`)."""

from datetime import UTC, date, datetime, timedelta
import json
from pathlib import Path

import polars as pl
import pytest

from perf import compact, store

NOW = datetime(2026, 6, 15, 12, tzinfo=UTC)
TODAY = NOW.date()
YESTERDAY = TODAY - timedelta(days=1)


@pytest.fixture(autouse=True)
def perf_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(tmp_path / "perf"))
    monkeypatch.setenv("GIGACHAD_MACHINE_FILE", str(tmp_path / "machine.yaml"))
    return tmp_path / "perf"


def write_raw(day: date, file_name: str, *names: str, broken_line: str = "") -> Path:
    shared_fields = {"at": f"{day}T10:00:00.000Z", "instance": "dev", "commit": "abc", "area": "http.request"}
    records = [shared_fields | {"name": name, "ms": 2.0, "outcome": "ok"} for name in names]
    path = store.raw_day_dir(day) / file_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{json.dumps(record)}\n" for record in records) + broken_line)
    return path


def detail_names(day: date) -> list[str]:
    return sorted(pl.read_parquet(store.day_records_path(day))["name"])


def summary_counts(day: date) -> dict[str, int]:
    summary = pl.read_parquet(store.day_summary_path(day))
    return dict(zip(summary["name"], summary["count"], strict=True))


def test_a_finished_day_becomes_records_and_summary(capsys: pytest.CaptureFixture[str]) -> None:
    raw_path = write_raw(YESTERDAY, "backend-1-a.jsonl", "first", "second", broken_line='{"at": "cut')

    compact.compact(NOW)

    assert detail_names(YESTERDAY) == ["first", "second"]
    assert summary_counts(YESTERDAY) == {"first": 1, "second": 1}
    assert not raw_path.exists()
    assert capsys.readouterr().out == f"{YESTERDAY}: compacted 2 records, skipped 1 broken lines\n"


def test_a_second_run_changes_nothing(perf_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_raw(YESTERDAY, "backend-1-a.jsonl", "first")
    compact.compact(NOW)
    files_after_first_run = {path: path.read_bytes() for path in perf_dir.rglob("*") if path.is_file()}
    capsys.readouterr()

    compact.compact(NOW)

    assert {path: path.read_bytes() for path in perf_dir.rglob("*") if path.is_file()} == files_after_first_run
    assert capsys.readouterr().out == ""


def test_a_run_after_a_crash_before_deleting_doubles_nothing() -> None:
    raw_path = write_raw(YESTERDAY, "backend-1-a.jsonl", "first")
    raw_text = raw_path.read_text()
    compact.compact(NOW)
    # What a crash after writing and before deleting leaves behind.
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(raw_text)

    compact.compact(NOW)

    assert detail_names(YESTERDAY) == ["first"]
    assert summary_counts(YESTERDAY) == {"first": 1}
    assert not raw_path.exists()


def test_late_raw_files_join_a_compacted_day() -> None:
    write_raw(YESTERDAY, "backend-1-a.jsonl", "first")
    compact.compact(NOW)
    write_raw(YESTERDAY, "backend-2-b.jsonl", "late")

    compact.compact(NOW)

    assert detail_names(YESTERDAY) == ["first", "late"]
    assert summary_counts(YESTERDAY) == {"first": 1, "late": 1}


@pytest.mark.parametrize(
    ("day", "now"),
    [
        pytest.param(TODAY, NOW, id="today"),
        pytest.param(YESTERDAY, datetime(2026, 6, 15, 0, 9, tzinfo=UTC), id="ended 9 minutes ago"),
    ],
)
def test_an_unfinished_day_is_untouched(day: date, now: datetime) -> None:
    raw_path = write_raw(day, "backend-1-a.jsonl", "first")

    compact.compact(now)

    assert raw_path.exists()
    assert not store.day_records_path(day).exists()


def test_detail_older_than_the_age_limit_is_removed_and_its_summary_stays() -> None:
    oldest_kept_day = TODAY - timedelta(days=90)
    expired_day = TODAY - timedelta(days=91)
    write_raw(oldest_kept_day, "backend-1-a.jsonl", "kept")
    write_raw(expired_day, "backend-1-a.jsonl", "expired")

    compact.compact(NOW)

    assert detail_names(oldest_kept_day) == ["kept"]
    assert not store.day_records_path(expired_day).exists()
    assert summary_counts(expired_day) == {"expired": 1}


def test_the_oldest_detail_is_removed_until_the_size_limit_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    older_day = TODAY - timedelta(days=2)
    write_raw(older_day, "backend-1-a.jsonl", "older")
    write_raw(YESTERDAY, "backend-1-a.jsonl", "newer")
    compact.compact(NOW)
    monkeypatch.setattr(compact, "MAX_DETAIL_BYTES", store.day_records_path(YESTERDAY).stat().st_size)

    compact.compact(NOW)

    assert not store.day_records_path(older_day).exists()
    assert summary_counts(older_day) == {"older": 1}
    assert detail_names(YESTERDAY) == ["newer"]


def test_late_raw_files_of_a_removed_day_leave_its_summary() -> None:
    expired_day = TODAY - timedelta(days=91)
    write_raw(expired_day, "backend-1-a.jsonl", "first")
    compact.compact(NOW)
    late_path = write_raw(expired_day, "backend-2-b.jsonl", "late")

    compact.compact(NOW)

    assert summary_counts(expired_day) == {"first": 1}
    assert late_path.exists()
