"""What the reports over performance records share: which records they take and compare, their figures, texts and tables."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import get_args
from zoneinfo import ZoneInfo

import polars as pl

from perf import store
from perf.recorder import COMMIT_LENGTH, Instance, data_dir

# Detail days are kept for 90 days by default: an older commit has no records left to compare with.
COMMIT_LOOKBACK_DAYS = 90

# Days are UTC days, as the files are cut there; clock times are printed and read in this zone.
READER_ZONE = ZoneInfo("Europe/Berlin")

INTERACTION_AREA = "browser.interaction"
SAMPLE_AREA = "sample"
MACHINE_SAMPLE_AREA = "sample.machine"
# Who recorded something: the instances of the app, and `agent` for the browsers that agents drive.
INSTANCES = (*get_args(Instance), "agent")
INSTANCES_LEFT_OUT = ("preview", "agent")

# A sample tells of the 10 s before it, so an event belongs to the next sample; some more, as the sampler is not punctual.
SAMPLE_REACH = timedelta(seconds=15)
SLOW_UNDER_LOAD_FACTOR = 1.5
MIN_EVENTS_FOR_PERCENTILES = 5

GROUP_KEYS = ["area", "name"]
SAMPLE_SCHEMA = pl.Schema({"at": pl.Datetime("ms", "UTC"), "is_loaded": pl.Boolean})


@dataclass(frozen=True)
class Selection:
    """Which records are asked for; None: all, for `instance` all but `INSTANCES_LEFT_OUT` unless `is_every_instance`."""

    area: str | None = None
    name: str | None = None
    instance: str | None = None
    is_every_instance: bool = False

    def matches(self) -> pl.Expr:
        """An area includes the areas below it (`model` -> `model.request`), a name every name that contains it."""
        condition = pl.lit(True)
        if self.area is not None:
            condition &= (pl.col("area") == self.area) | pl.col("area").str.starts_with(f"{self.area}.")
        if self.name is not None:
            condition &= pl.col("name").str.contains(self.name, literal=True)
        if not self.is_of_samples:
            condition &= ~pl.col("area").str.starts_with(f"{SAMPLE_AREA}.")
        if self.instance is not None or not self.is_every_instance:
            condition &= is_of_instance(self.instance)
        return condition

    @property
    def is_of_samples(self) -> bool:
        return (self.area or "").split(".")[0] == SAMPLE_AREA

    @property
    def record_noun(self) -> str:
        """What the asked records are called."""
        return "samples" if self.is_of_samples else "events"

    def __str__(self) -> str:
        parts = {"area": self.area, "name": self.name}
        texts = [f"{part} {value}" for part, value in parts.items() if value is not None] or ["everything"]
        if self.instance is not None or not self.is_every_instance:
            texts.append(instance_text(self.instance))
        return ", ".join(texts)


@dataclass(frozen=True)
class Baseline:
    """The earlier records the figures are compared with; sums compare only between periods of equal length."""

    label: str
    records: pl.LazyFrame
    is_equal_period: bool


def select_records(start: date, end: date, selection: Selection, against_commit: str | None = None) -> tuple[pl.LazyFrame, Baseline]:
    """Return the asked records from `start` to `end` and the earlier ones, or those of a commit, to compare them with."""
    records = store.scan_records(start, end).filter(selection.matches())
    if against_commit is None:
        return records, _earlier_period(start, end, selection)
    return records.filter(~_is_of_commit(against_commit)), _commit_baseline(against_commit, start, end, selection)


def _earlier_period(start: date, end: date, selection: Selection) -> Baseline:
    """Take the period of equal length before `start`; when today is in the range, the earlier one ends at this hour too."""
    length = end - start + timedelta(days=1)
    earlier_start, earlier_end = start - length, start - timedelta(days=1)
    is_as_far = pl.col("at") < datetime.now(UTC) - length
    records = store.scan_records(earlier_start, earlier_end).filter(selection.matches() & is_as_far)
    return Baseline(f"{earlier_start} to {earlier_end}", records, is_equal_period=True)


def _commit_baseline(commit: str, start: date, end: date, selection: Selection) -> Baseline:
    records = store.scan_records(start - timedelta(days=COMMIT_LOOKBACK_DAYS), end)
    return Baseline(f"commit {commit}", records.filter(selection.matches() & _is_of_commit(commit)), is_equal_period=False)


def _is_of_commit(commit: str) -> pl.Expr:
    return pl.col("commit").str.starts_with(commit[:COMMIT_LENGTH])


def is_of_instance(instance: str | None) -> pl.Expr:
    """Tell the records of an instance; None: of all but previews and agents' browsers."""
    if instance is not None:
        return pl.col("instance") == instance
    return ~pl.col("instance").is_in(INSTANCES_LEFT_OUT).fill_null(False)


def measure_groups(records: pl.LazyFrame, samples: pl.DataFrame) -> pl.DataFrame:
    """Reduce records to one row per area and name: sums, percentiles, and p95 without the events under load.

    A long event counts as under load when the machine was loaded at its end; one without a sample does not.
    """
    records_with_load = records.sort("at").join_asof(samples.lazy(), on="at", strategy="forward", tolerance=SAMPLE_REACH)
    # A record with a `count` above 1 holds sums: it counts that often and is no single event.
    single_ms = pl.col("ms").filter(pl.col("count") == 1).drop_nulls()
    unloaded_ms = pl.col("ms").filter((pl.col("count") == 1) & ~pl.col("is_loaded").fill_null(False)).drop_nulls()
    not_modified_events = pl.col("count").filter(pl.col("outcome") == "not_modified").sum()
    figures = records_with_load.group_by(GROUP_KEYS).agg(
        pl.col("count").sum().alias("events"),
        store.sum_or_null("ms").alias("total_ms"),
        store.sum_or_null("bytes"),
        single_ms.quantile(0.5).alias("p50"),
        single_ms.quantile(0.95).alias("p95"),
        single_ms.len().alias("timed_events"),
        unloaded_ms.quantile(0.95).alias("unloaded_p95"),
        unloaded_ms.len().alias("unloaded_events"),
        (not_modified_events / pl.col("count").sum()).alias("not_modified_share"),
    )
    # Bytes are compared per event: their sum grows with how often something happened.
    bytes_per_event = (pl.col("bytes") / pl.col("events")).alias("bytes_per_event")
    return figures.with_columns(_is_slow_under_load(), bytes_per_event).collect()


def _is_slow_under_load() -> pl.Expr:
    """Tell the groups whose p95 comes from the loaded machine: without those events it is much lower, or cannot be told."""
    has_unloaded_figure = pl.col("unloaded_events") >= MIN_EVENTS_FOR_PERCENTILES
    is_raised_by_load = pl.col("p95") >= SLOW_UNDER_LOAD_FACTOR * pl.col("unloaded_p95")
    loaded_events = pl.col("timed_events") - pl.col("unloaded_events")
    is_seen_only_under_load = loaded_events >= MIN_EVENTS_FOR_PERCENTILES
    is_slow = pl.when(has_unloaded_figure).then(is_raised_by_load).otherwise(is_seen_only_under_load)
    return is_slow.alias("is_slow_under_load")


def compare(figures: pl.DataFrame, earlier_figures: pl.DataFrame) -> pl.DataFrame:
    """Add to each group its earlier figures as `earlier_<figure>`, null for a group that is new."""
    earlier = earlier_figures.select(*GROUP_KEYS, pl.col("total_ms", "p50", "p95", "bytes_per_event").name.prefix("earlier_"))
    return figures.join(earlier, on=GROUP_KEYS, how="left")


def rank_by_p95(figures: pl.DataFrame) -> pl.DataFrame:
    """Sort by p95, groups of too few events last: their p95 is just their slowest event."""
    has_enough_events = pl.col("timed_events") >= MIN_EVENTS_FOR_PERCENTILES
    return figures.drop_nulls("p95").sort(has_enough_events, "p95", descending=True)


def instance_text(instance: str | None) -> str:
    return f"instance {instance}" if instance is not None else f"without instances {' and '.join(INSTANCES_LEFT_OUT)}"


def no_records_text(start: date, end: date, subject: str) -> str:
    return f"No performance records of {subject} from {range_text(start, end)} in {data_dir()}."


def range_text(start: date, end: date) -> str:
    """Name the UTC days from `start` to `end`, both included, and when they begin and end for the reader."""
    begins_at, ends_at = (
        start_of_day(day).astimezone(READER_ZONE) for day in (start, end + timedelta(days=1))
    )
    return f"{start} to {end} (UTC days: {begins_at:%Y-%m-%d %H:%M} to {ends_at:%Y-%m-%d %H:%M} Europe/Berlin)"


def start_of_day(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def clock_text(at: datetime) -> str:
    """Format a time for the reader; CET or CEST tells apart the hour that comes twice in autumn."""
    return f"{at.astimezone(READER_ZONE):%Y-%m-%d %H:%M:%S %Z}"


def baseline_line(baseline: Baseline, selection: Selection) -> str:
    extent = baseline.records.select(pl.col("count").sum().alias("events"), pl.col("date").n_unique().alias("days")).collect()
    events, days = extent.row(0)
    if not events:
        return f"Change: none shown, no records of {baseline.label}"
    rest = "" if baseline.is_equal_period else "; its own records in the range are left out of the figures"
    return f"Change (+-) against {baseline.label}: {events:,} {selection.record_noun} on {days} days{rest}"


def broken_lines_line(start: date, end: date) -> str:
    return f"Broken raw lines skipped: {store.count_broken_lines(start, end):,} (known only for days not compacted yet)"


def shown_of(shown: pl.DataFrame, found: pl.DataFrame) -> str:
    return f"{len(shown)}" if len(shown) == len(found) else f"{len(shown)} of {len(found)}"


def format_ms(ms: float | None) -> str:
    if ms is None:
        return "-"
    if ms < 10:
        return f"{ms:.1f} ms"
    if ms < 1_000:
        return f"{ms:.0f} ms"
    if ms < 120_000:
        return f"{ms / 1_000:.1f} s"
    return f"{ms / 60_000:,.1f} min"


def format_bytes(size: float | None) -> str:
    if size is None:
        return "-"
    if size < 1_000:
        return f"{size:.0f} B"
    if size < 1_000_000:
        return f"{size / 1_000:.1f} kB"
    return f"{size / 1_000_000:,.1f} MB"


def format_count(count: float | None) -> str:
    return "-" if count is None else f"{count:,}"


def format_change(new: float | None, old: float | None) -> str:
    if new is None or not old:
        return "-"
    return f"{new / old - 1:+.0%}"


def format_table(columns: Sequence[str], rows: Sequence[Sequence[str]], left_aligned: set[int]) -> list[str]:
    """Align cells into lines, the column names first."""
    lines = [columns, *rows]
    widths = [max(len(line[index]) for line in lines) for index in range(len(columns))]

    def align(cell: str, index: int) -> str:
        return cell.ljust(widths[index]) if index in left_aligned else cell.rjust(widths[index])

    return ["  ".join(align(cell, index) for index, cell in enumerate(line)).rstrip() for line in lines]


def add_range_arguments(parser: argparse.ArgumentParser, default_days: int) -> None:
    parser.add_argument("--from", dest="start", type=date.fromisoformat, help=f"first UTC day, default {default_days} days up to --to")
    parser.add_argument("--to", dest="end", type=date.fromisoformat, help="last UTC day, default today")
    parser.add_argument("--instance", choices=INSTANCES, help=f"default all but {' and '.join(INSTANCES_LEFT_OUT)}")


def complete_range(parser: argparse.ArgumentParser, options: argparse.Namespace, default_days: int) -> None:
    """Fill in the days that were not given, and refuse a range that ends before it starts."""
    options.end = options.end or datetime.now(UTC).date()
    options.start = options.start or options.end - timedelta(days=default_days - 1)
    if options.start > options.end:
        parser.error(f"--from {options.start} lies after --to {options.end}")
