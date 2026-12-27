"""Read performance records: the one way reports, compaction, benchmarks and own analyses get at them.

- Consumes the files that `perf/recorder.py` (raw lines) and `perf/compact.py` (Parquet per day) write below `data_dir()`
- Provides them as polars frames with the columns of `RECORD_SCHEMA` and `SUMMARY_SCHEMA`, whatever a file lacks
- Never imported by a serving process: polars would cost it memory and start time
- Raw files are read before the compacted days are listed: compaction writes a day's Parquet and then deletes its raw
  files, so in this order a record is found in at least one place, and `source` keeps it from counting twice
"""

from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from perf.recorder import data_dir

LINE_SCHEMA = pl.Schema(
    {
        "at": pl.Datetime("ms", "UTC"),
        "instance": pl.String,
        "commit": pl.String,
        "area": pl.String,
        "name": pl.String,
        "ms": pl.Float64,
        "bytes": pl.Int64,
        "count": pl.Int64,
        "outcome": pl.String,
        "trace": pl.String,
        "detail": pl.String,
    }
)
RECORD_SCHEMA = pl.Schema({**LINE_SCHEMA, "date": pl.Date, "source": pl.String})
SUMMARY_KEYS = ("date", "instance", "commit", "area", "name")
SUMMARY_SCHEMA = pl.Schema(
    {
        **{key: RECORD_SCHEMA[key] for key in SUMMARY_KEYS},
        "count": pl.Int64,
        "p50": pl.Float64,
        "p95": pl.Float64,
        "p99": pl.Float64,
        "bytes": pl.Int64,
        "total_ms": pl.Float64,
    }
)


def raw_day_dir(day: date) -> Path:
    """Return the folder of the raw files written on a UTC day."""
    return data_dir() / "raw" / day.isoformat()


def day_records_path(day: date) -> Path:
    """Return the Parquet file of a compacted day."""
    return data_dir() / "days" / f"date={day.isoformat()}" / "records.parquet"


def day_summary_path(day: date) -> Path:
    """Return the Parquet file of a day's stored summary."""
    return data_dir() / "summary" / f"date={day.isoformat()}" / "summary.parquet"


def raw_days() -> list[date]:
    """Return the days that have raw files, oldest first."""
    return sorted({date.fromisoformat(path.parent.name) for path in (data_dir() / "raw").glob("*/*.jsonl")})


def scan_records(start: date, end: date) -> pl.LazyFrame:
    """Read the records written from `start` to `end`, both included, from compacted days and raw lines."""
    days = list(_days_between(start, end))
    raw_records = pl.concat([_empty_frame(RECORD_SCHEMA), *(scan_raw_day(day) for day in days)])
    compacted_records = _scan_parquet_days([day_records_path(day) for day in days], RECORD_SCHEMA)
    compacted_records = compacted_records.with_columns(pl.col("count").fill_null(1))
    compacted_sources = compacted_records.select("date", "source").unique()
    uncompacted_records = raw_records.join(compacted_sources, on=["date", "source"], how="anti")
    return pl.concat([compacted_records, uncompacted_records])


def scan_raw_day(day: date) -> pl.LazyFrame:
    """Read the raw lines of a day, leaving out broken ones."""
    return _parse_raw_day(day).filter(~_is_broken()).with_columns(pl.col("count").fill_null(1))


def count_broken_lines(start: date, end: date) -> int:
    """Count the raw lines from `start` to `end`, both included, that hold no readable record."""
    return sum(_parse_raw_day(day).select(_is_broken().sum()).collect().item() for day in _days_between(start, end))


def scan_summary(start: date, end: date) -> pl.LazyFrame:
    """Read the stored summaries from `start` to `end`, both included, and summarize the days without one."""
    days = list(_days_between(start, end))
    summarized_days = [day for day in days if day_summary_path(day).exists()]
    stored_summaries = _scan_parquet_days([day_summary_path(day) for day in summarized_days], SUMMARY_SCHEMA)
    fresh_summaries = [summarize(scan_records(day, day)) for day in days if day not in summarized_days]
    return pl.concat([stored_summaries, *fresh_summaries])


def summarize(records: pl.LazyFrame) -> pl.LazyFrame:
    """Reduce records to one row per day, instance, commit, area and name; percentiles over `ms`."""
    percentiles = [pl.col("ms").quantile(percent / 100).alias(f"p{percent}") for percent in (50, 95, 99)]
    summary = records.group_by(SUMMARY_KEYS).agg(
        pl.col("count").sum(),
        *percentiles,
        pl.col("bytes").sum(),
        pl.col("ms").sum().alias("total_ms"),
    )
    return summary.sort(SUMMARY_KEYS)


def _days_between(start: date, end: date) -> Iterator[date]:
    return (start + timedelta(days=offset) for offset in range((end - start).days + 1))


def _empty_frame(schema: pl.Schema) -> pl.LazyFrame:
    return pl.LazyFrame(schema=schema)


def _scan_parquet_days(paths: list[Path], schema: pl.Schema) -> pl.LazyFrame:
    """Read the existing files among `paths`; a column an older file lacks is null, one the schema lacks is dropped."""
    existing_paths = [path for path in paths if path.exists()]
    if not existing_paths:
        return _empty_frame(schema)
    frame = pl.scan_parquet(
        existing_paths,
        schema=schema,
        hive_schema={"date": pl.Date},
        missing_columns="insert",
        extra_columns="ignore",
    )
    return frame.select(schema.names())


def _parse_raw_day(day: date) -> pl.LazyFrame:
    """Parse each raw line of a day; what a line does not hold in readable form is null."""
    lines = [
        pl.LazyFrame({"line": _read_lines(path)}, schema={"line": pl.String}).with_columns(source=pl.lit(path.name))
        for path in sorted(raw_day_dir(day).glob("*.jsonl"))
    ]
    all_lines = pl.concat([_empty_frame(pl.Schema({"line": pl.String, "source": pl.String})), *lines])
    fields = [_parse_field(name, dtype) for name, dtype in LINE_SCHEMA.items()]
    return all_lines.select(*fields, pl.lit(day).alias("date"), "source")


def _read_lines(path: Path) -> list[str]:
    """Return the file's lines that are not empty; none when compaction has just removed the file."""
    try:
        # A line cut inside a character must not make the whole file unreadable.
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return []
    return [line for line in text.split("\n") if line]


def _parse_field(name: str, dtype: pl.DataType) -> pl.Expr:
    text = pl.col("line").str.json_path_match(f"$.{name}")
    if isinstance(dtype, pl.Datetime):
        return text.str.to_datetime(time_unit=dtype.time_unit, time_zone=dtype.time_zone, strict=False).alias(name)
    return text.cast(dtype, strict=False).alias(name)


def _is_broken() -> pl.Expr:
    """Tell a line without the fields that say what happened when: cut off, or not a record at all."""
    return pl.any_horizontal(pl.col("at", "area", "name").is_null())
