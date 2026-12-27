"""Turn every finished day of raw performance records into Parquet and limit how much detail is kept.

- Consumes the raw files of `perf/recorder.py` through `perf/store.py`, and the `perfDetailDays` machine setting
- Provides `python -m perf.compact`: per finished day `records.parquet` and `summary.parquet`, one printed line per day
  compacted or removed. The backend runs it, and several instances may do so on the same folder
- One run at a time (`compact.lock`). Per day the order is records, summary, then deleting the raw files, each Parquet
  read back before it atomically replaces the old one: a run after a crash repeats the day without doubling a record
- A day whose detail was removed cannot take late raw files: its summary could not be rebuilt, so they stay as they are
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
import fcntl
import os
from pathlib import Path
import sys

import polars as pl

from perf.recorder import data_dir
from perf.store import (
    count_broken_lines,
    day_records_path,
    day_summary_path,
    raw_day_dir,
    raw_days,
    scan_records,
    summarize,
)

# The app's packages lie in `src/`, which `python -m` from the root does not search.
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from lib.foundation.machine_settings import machine_settings  # noqa: E402

# A writer may still finish a line of a day that has just ended.
GRACE_PERIOD = timedelta(minutes=10)
MAX_DETAIL_BYTES = 2 * 1024**3


def compact(now: datetime) -> None:
    """Compact the days finished at `now`, then remove the detail beyond the limits."""
    with _compaction_lock():
        for day in raw_days():
            if _is_finished(day, now):
                _compact_day(day)
        _remove_old_detail(now.date())


@contextmanager
def _compaction_lock() -> Iterator[None]:
    data_dir().mkdir(parents=True, exist_ok=True)
    with (data_dir() / "compact.lock").open("ab") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


def _is_finished(day: date, now: datetime) -> bool:
    day_end = datetime.combine(day + timedelta(days=1), time(), UTC)
    return now >= day_end + GRACE_PERIOD


def _compact_day(day: date) -> None:
    """Merge the day's raw files into its Parquet file, rewrite its summary and delete the raw files."""
    raw_paths = sorted(raw_day_dir(day).glob("*.jsonl"))
    is_detail_removed = day_summary_path(day).exists() and not day_records_path(day).exists()
    if is_detail_removed:
        print(f"{day}: left {len(raw_paths)} late raw files, the day's detail is already removed")
        return

    records = scan_records(day, day).sort("area", "name", "at").collect()
    broken_line_count = count_broken_lines(day, day)
    _write_parquet(records, day_records_path(day))
    _write_parquet(summarize(records.lazy()).collect(), day_summary_path(day))

    for raw_path in raw_paths:
        raw_path.unlink()
    if not any(raw_day_dir(day).iterdir()):
        raw_day_dir(day).rmdir()
    print(f"{day}: compacted {records.height} records, skipped {broken_line_count} broken lines")


def _write_parquet(frame: pl.DataFrame, path: Path) -> None:
    """Put `frame` at `path` in one step, once what reached the disk holds all its rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_name(f"{path.name}.partial")
    with partial_path.open("wb") as file:
        frame.write_parquet(file, compression="zstd")
        file.flush()
        os.fsync(file.fileno())

    written_row_count = pl.scan_parquet(partial_path, hive_partitioning=False).select(pl.len()).collect().item()
    if written_row_count != frame.height:
        raise OSError(f"{partial_path} holds {written_row_count} rows, expected {frame.height}")
    partial_path.replace(path)
    _sync_folder(path.parent)


def _sync_folder(folder: Path) -> None:
    """Make a rename in `folder` survive a power loss."""
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _remove_old_detail(today: date) -> None:
    """Remove the records of days beyond the age limit, then of the oldest days until the size limit holds."""
    age_limit_days = machine_settings().perf_detail_days
    records_paths = {
        date.fromisoformat(path.parent.name.removeprefix("date=")): path
        for path in (data_dir() / "days").glob("date=*/records.parquet")
    }
    detail_bytes = sum(path.stat().st_size for path in records_paths.values())

    for day, path in sorted(records_paths.items()):
        if (today - day).days > age_limit_days:
            reason = f"older than {age_limit_days} days"
        elif detail_bytes > MAX_DETAIL_BYTES:
            reason = "over the size limit"
        else:
            break
        detail_bytes -= path.stat().st_size
        path.unlink()
        path.parent.rmdir()
        print(f"{day}: removed detail, {reason}")


if __name__ == "__main__":
    compact(datetime.now(UTC))
