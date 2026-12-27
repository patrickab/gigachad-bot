"""Answer where the app's time goes: `uv run python -m perf.report`, the worst bottlenecks in about 40 lines.

- Consumes the records of `perf/store.py`. The load comes from those of area `sample.machine` and from the samples of the
  agent factory's sampler (`packages/agent-factory/src/base/machine-sampler.ts`), the only ones of older days
- Provides the report as text, and to `perf/follow.py`, `perf/browser_report.py` and `perf/moment_report.py` its selection,
  formats and table
- `--browser` and the table of the longest waits come from `perf/browser_report.py`, `--at`, `--slowest` and the machine's
  state of a trace from `perf/moment_report.py`. Both import this module: they are imported only where they are used
- Days are UTC days, as the files are cut there; clock times are printed and read in Europe/Berlin
- Samples (`sample.*`) tell a state and are no events: they are left out unless their area is asked for
- Without `--instance` previews and agents' browsers are left out: they are not what the user waited for
- Records with a `count` above 1 hold sums: they count that often and take no part in percentiles
- Bytes are compared per event: their sum grows with how often something happened
- Model time and benchmarks have tables of their own: only the rest is time the app itself can save
"""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
import os
from pathlib import Path
import socket
from typing import get_args
from zoneinfo import ZoneInfo

import polars as pl

from perf import store
from perf.recorder import COMMIT_LENGTH, Instance, data_dir

DEFAULT_DAYS = 7
# Detail days are kept for 90 days by default: an older commit has no records left to compare with.
COMMIT_LOOKBACK_DAYS = 90

READER_ZONE = ZoneInfo("Europe/Berlin")

INTERACTION_AREA = "browser.interaction"
SAMPLE_AREA = "sample"
MACHINE_SAMPLE_AREA = "sample.machine"
# Who recorded something: the instances of the app, and `agent` for the browsers that agents drive.
INSTANCES = (*get_args(Instance), "agent")
INSTANCES_LEFT_OUT = ("preview", "agent")

MAIN_TABLE_ROWS = 6
SIDE_TABLE_ROWS = 3
TRACE_ROWS = 35

LOADED_STALLED_SHARE = 0.3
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


def main(arguments: Sequence[str] | None = None) -> None:
    options = _parse_arguments(arguments)
    is_every_instance = options.trace is not None or options.moment is not None
    selection = Selection(options.area, options.name, options.instance, is_every_instance)
    if options.trace is not None:
        print(trace_report(options.start, options.end, selection, options.trace))
    elif options.moment is not None:
        from perf.moment_report import moment_report

        print(moment_report(options.moment, selection))
    elif options.slowest:
        from perf.moment_report import slowest_report

        print(slowest_report(options.start, options.end, selection))
    elif options.browser:
        from perf.browser_report import browser_report

        print(browser_report(options.start, options.end, selection, options.against_commit))
    else:
        print(bottleneck_report(options.start, options.end, selection, options.against_commit))


def bottleneck_report(start: date, end: date, selection: Selection, against_commit: str | None = None) -> str:
    """Rank what took the most time from `start` to `end`, both included, and compare it with earlier records."""
    records, baseline = select_records(start, end, selection, against_commit)
    samples = read_machine_samples(start, end)
    figures = compare(measure_groups(records, samples), measure_groups(baseline.records, samples.clear()))
    if figures.is_empty():
        return no_records_text(start, end, str(selection))

    header = [
        f"Performance {range_text(start, end)}, {selection}: {figures['events'].sum():,} {selection.record_noun}",
        baseline_line(baseline, selection),
        *_machine_lines(samples),
        broken_lines_line(start, end),
        "Areas nest: a request includes the git, factory and engine calls it waited for.",
    ]
    is_browser = pl.col("area").str.starts_with("browser.")
    is_browser_asked = (selection.area or "").startswith("browser")
    is_in_other_tables = pl.col("area") != INTERACTION_AREA if is_browser_asked else ~is_browser
    tables = [
        *_longest_waits(figures.filter(pl.col("area") == INTERACTION_AREA), records, start, end),
        *_bottleneck_tables(figures.filter(is_in_other_tables), selection, baseline, has_samples=not samples.is_empty()),
    ]
    return "\n\n".join(["\n".join(header), *tables])


def select_records(start: date, end: date, selection: Selection, against_commit: str | None = None) -> tuple[pl.LazyFrame, Baseline]:
    """Return the asked records from `start` to `end` and the earlier ones, or those of a commit, to compare them with."""
    records = store.scan_records(start, end).filter(selection.matches())
    if against_commit is None:
        return records, _earlier_period(start, end, selection)
    return records.filter(~_is_of_commit(against_commit)), _commit_baseline(against_commit, start, end, selection)


def trace_report(start: date, end: date, selection: Selection, trace: str) -> str:
    """Show the records of one action in the order they started, whichever process wrote them."""
    is_asked = selection.matches() & (pl.col("trace") == trace)
    started_at = (pl.col("at") - pl.duration(microseconds=pl.col("ms").fill_null(0) * 1000)).alias("started_at")
    records = store.scan_records(start, end).filter(is_asked).with_columns(started_at).collect()
    if records.is_empty():
        return no_records_text(start, end, f"trace {trace}, {selection}")

    first_start = records.select(pl.col("started_at").min()).item()
    longest_records = records.sort("ms", descending=True, nulls_last=True).head(TRACE_ROWS)
    since_start = (pl.col("started_at") - first_start).dt.total_milliseconds().alias("since_start_ms")
    # The longer of two that start together comes first: it is the one that contains the other.
    shown_records = longest_records.with_columns(since_start).sort("started_at", "ms", descending=[False, True], nulls_last=True)

    from perf.moment_report import machine_line

    omission = ", the longest" if len(shown_records) < len(records) else ""
    header = [
        f"Trace {trace}, from {clock_text(first_start)} (Europe/Berlin): {shown_of(shown_records, records)} records{omission}",
        machine_line("when its longest record ended", longest_records["at"][0]),
        *_machine_lines(read_machine_samples(start, end)),
        broken_lines_line(start, end),
    ]
    rows = [
        [
            f"+{format_ms(record['since_start_ms'])}",
            _process_name(record["source"]),
            record["area"],
            record["name"],
            format_ms(record["ms"]),
            format_bytes(record["bytes"]),
            record["outcome"] or "-",
            record["detail"] or "",
        ]
        for record in shown_records.iter_rows(named=True)
    ]
    columns = ["start", "process", "area", "name", "time", "bytes", "outcome", "detail"]
    return "\n".join([*header, "", *format_table(columns, rows, left_aligned={1, 2, 3, 6, 7})])


def read_machine_samples(start: date, end: date) -> pl.DataFrame:
    """Read when this machine was loaded: `at`, `is_loaded`, oldest first; empty where no sampler ran.

    Reaches `SAMPLE_REACH` into the day after `end`: there lies the sample of the last events.
    """
    day_after = end + timedelta(days=1)
    range_start, range_end = _start_of_day(start), _start_of_day(day_after) + SAMPLE_REACH
    stalled_shares = pl.concat([_recorded_stalled_shares(start, day_after), _factory_stalled_shares(start, day_after)])
    is_loaded = (pl.col("cpu_stalled_share") >= LOADED_STALLED_SHARE).alias("is_loaded")
    samples = stalled_shares.drop_nulls().filter(pl.col("at").is_between(range_start, range_end))
    return samples.select("at", is_loaded).sort("at")


def _recorded_stalled_shares(start: date, end: date) -> pl.DataFrame:
    samples = store.scan_records(start, end).filter(pl.col("area") == MACHINE_SAMPLE_AREA)
    stalled_share = pl.col("detail").str.json_path_match("$.cpu_stalled_share").cast(pl.Float64, strict=False)
    return samples.select("at", stalled_share.alias("cpu_stalled_share")).collect()


def _factory_stalled_shares(start: date, end: date) -> pl.DataFrame:
    agent_dir = Path(os.environ.get("PI_CODING_AGENT_DIR") or Path.home() / ".pi" / "agent")
    samples_dir = agent_dir / "factory" / "run-facts" / "machine" / "samples"
    paths = [path for path in samples_dir.glob("*.jsonl") if start.isoformat() <= path.stem <= end.isoformat()]
    if not paths:
        return pl.DataFrame(schema={"at": SAMPLE_SCHEMA["at"], "cpu_stalled_share": pl.Float64})

    fields = pl.Schema({"at": pl.String, "machine": pl.String, "cpuStalledShare": pl.Float64})
    samples = pl.concat(pl.read_ndjson(path, schema=fields, ignore_errors=True) for path in paths)
    own_samples = samples.filter(pl.col("machine") == socket.gethostname())
    sampled_at = pl.col("at").str.to_datetime(time_unit="ms", time_zone="UTC", strict=False)
    return own_samples.select(sampled_at, pl.col("cpuStalledShare").alias("cpu_stalled_share"))


def _start_of_day(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def measure_groups(records: pl.LazyFrame, samples: pl.DataFrame) -> pl.DataFrame:
    """Reduce records to one row per area and name: sums, percentiles, and p95 without the events under load.

    A long event counts as under load when the machine was loaded at its end; one without a sample does not.
    """
    records_with_load = records.sort("at").join_asof(samples.lazy(), on="at", strategy="forward", tolerance=SAMPLE_REACH)
    single_ms = pl.col("ms").filter(pl.col("count") == 1).drop_nulls()
    unloaded_ms = pl.col("ms").filter((pl.col("count") == 1) & ~pl.col("is_loaded").fill_null(False)).drop_nulls()
    not_modified_events = pl.col("count").filter(pl.col("outcome") == "not_modified").sum()
    figures = records_with_load.group_by(GROUP_KEYS).agg(
        pl.col("count").sum().alias("events"),
        _sum_or_null("ms").alias("total_ms"),
        _sum_or_null("bytes").alias("bytes"),
        single_ms.quantile(0.5).alias("p50"),
        single_ms.quantile(0.95).alias("p95"),
        single_ms.len().alias("timed_events"),
        unloaded_ms.quantile(0.95).alias("unloaded_p95"),
        unloaded_ms.len().alias("unloaded_events"),
        (not_modified_events / pl.col("count").sum()).alias("not_modified_share"),
    )
    bytes_per_event = (pl.col("bytes") / pl.col("events")).alias("bytes_per_event")
    return figures.with_columns(_is_slow_under_load(), bytes_per_event).collect()


def compare(figures: pl.DataFrame, earlier_figures: pl.DataFrame) -> pl.DataFrame:
    """Add to each group its earlier figures as `earlier_<figure>`, null for a group that is new."""
    earlier = earlier_figures.select(*GROUP_KEYS, pl.col("total_ms", "p50", "p95", "bytes_per_event").name.prefix("earlier_"))
    return figures.join(earlier, on=GROUP_KEYS, how="left")


def rank_by_total(figures: pl.DataFrame) -> pl.DataFrame:
    return figures.drop_nulls("total_ms").sort("total_ms", descending=True)


def rank_by_p95(figures: pl.DataFrame) -> pl.DataFrame:
    """Sort by p95, groups of too few events last: their p95 is just their slowest event."""
    has_enough_events = pl.col("timed_events") >= MIN_EVENTS_FOR_PERCENTILES
    return figures.drop_nulls("p95").sort(has_enough_events, "p95", descending=True)


def is_of_instance(instance: str | None) -> pl.Expr:
    """Tell the records of an instance; None: of all but previews and agents' browsers."""
    if instance is not None:
        return pl.col("instance") == instance
    return ~pl.col("instance").is_in(INSTANCES_LEFT_OUT).fill_null(False)


def instance_text(instance: str | None) -> str:
    return f"instance {instance}" if instance is not None else f"without instances {' and '.join(INSTANCES_LEFT_OUT)}"


def no_records_text(start: date, end: date, subject: str) -> str:
    return f"No performance records of {subject} from {range_text(start, end)} in {data_dir()}."


def range_text(start: date, end: date) -> str:
    """Name the UTC days from `start` to `end`, both included, and when they begin and end for the reader."""
    begins_at, ends_at = (
        _start_of_day(day).astimezone(READER_ZONE) for day in (start, end + timedelta(days=1))
    )
    return f"{start} to {end} (UTC days: {begins_at:%Y-%m-%d %H:%M} to {ends_at:%Y-%m-%d %H:%M} Europe/Berlin)"


def clock_text(at: datetime) -> str:
    """Format a time for the reader; CET or CEST tells apart the hour that comes twice in autumn."""
    return f"{at.astimezone(READER_ZONE):%Y-%m-%d %H:%M:%S %Z}"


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


def _parse_arguments(arguments: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="perf.report", description="The app's worst bottlenecks, by total time and by p95.")
    add_range_arguments(parser, DEFAULT_DAYS)
    parser.add_argument("--area", help="an area with those below it, e.g. http.request (shows the share of 304) or model")
    parser.add_argument("--name", help="a part of the name, e.g. of a route")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--trace", help="show the records of one action, of all processes and instances, in order")
    choice.add_argument("--against-commit", metavar="COMMIT", help="compare with this commit's records, not with the period before")
    choice.add_argument(
        "--at",
        dest="moment",
        type=reader_time,
        metavar='"YYYY-MM-DD HH:MM[:SS]"',
        help="what ran at this time in Europe/Berlin, of all instances: machine, processes, agents, slowest events",
    )
    choice.add_argument("--slowest", action="store_true", help="the slowest single events, each with the machine's state at its end")
    parser.add_argument("--browser", action="store_true", help="what the user felt: split waits, traffic, smoothness, memory")
    options = parser.parse_args(arguments)
    if options.browser and (options.area is not None or options.trace is not None):
        parser.error("--browser has its own areas: give it neither --area nor --trace")
    if options.browser and (options.moment is not None or options.slowest):
        parser.error("--browser is a report of its own: give it neither --at nor --slowest")
    if options.moment is not None and (options.start is not None or options.end is not None):
        parser.error("--at names the time: give it neither --from nor --to")
    complete_range(parser, options, DEFAULT_DAYS)
    return options


def reader_time(text: str) -> datetime:
    """Read a clock time of Europe/Berlin, in the hour that comes twice in autumn its first; the seconds may be missing."""
    clock_format = "%H:%M:%S" if text.count(":") == 2 else "%H:%M"
    asked_time = datetime.strptime(text, f"%Y-%m-%d {clock_format}").replace(tzinfo=READER_ZONE)
    moment = asked_time.astimezone(UTC)
    is_skipped_in_spring = moment.astimezone(READER_ZONE).time() != asked_time.time()
    if is_skipped_in_spring:
        raise argparse.ArgumentTypeError(f"{text} does not exist in Europe/Berlin: the clock was put forward")
    return moment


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


def baseline_line(baseline: Baseline, selection: Selection) -> str:
    extent = baseline.records.select(pl.col("count").sum().alias("events"), pl.col("date").n_unique().alias("days")).collect()
    events, days = extent.row(0)
    if not events:
        return f"Change: none shown, no records of {baseline.label}"
    rest = "" if baseline.is_equal_period else "; its own records in the range are left out of the figures"
    return f"Change (+-) against {baseline.label}: {events:,} {selection.record_noun} on {days} days{rest}"


def _machine_lines(samples: pl.DataFrame) -> list[str]:
    if samples.is_empty():
        return ["Machine: no samples in this range, so slowness under load is not told apart"]
    loaded_share = samples.select(pl.col("is_loaded").mean()).item()
    return [
        f"Machine: loaded in {loaded_share:.0%} of {len(samples):,} samples, "
        f"i.e. work waited for a core at least {LOADED_STALLED_SHARE:.0%} of the time"
    ]


def broken_lines_line(start: date, end: date) -> str:
    return f"Broken raw lines skipped: {store.count_broken_lines(start, end):,} (known only for days not compacted yet)"


def _longest_waits(interactions: pl.DataFrame, records: pl.LazyFrame, start: date, end: date) -> list[str]:
    """Render the interactions the user waited for longest, nothing when none was recorded."""
    if interactions.is_empty():
        return []
    from perf.browser_report import interaction_table

    return [interaction_table("The user's longest waits", interactions, records, start, end, SIDE_TABLE_ROWS)]


def _bottleneck_tables(figures: pl.DataFrame, selection: Selection, baseline: Baseline, *, has_samples: bool) -> list[str]:
    """Render the first kind of time that is present in full, by total and by p95, and the others in short."""
    is_model = pl.col("area").str.starts_with("model.")
    is_benchmark = pl.col("area").str.starts_with("bench.")
    kinds = {"Own time": ~is_model & ~is_benchmark, "Model time": is_model, "Benchmarks": is_benchmark}

    def render(title: str, ranked_figures: pl.DataFrame, row_limit: int) -> str:
        shown_figures = ranked_figures.head(row_limit)
        columns = _table_columns(shown_figures, baseline, has_samples=has_samples)
        rows = [[cell(figure) for cell in columns.values()] for figure in shown_figures.iter_rows(named=True)]
        titled_columns = [f"{title} ({shown_of(shown_figures, ranked_figures)})", *list(columns)[1:]]
        return "\n".join(format_table(titled_columns, rows, left_aligned={0, 1, len(columns) - 1}))

    tables: list[str] = []
    for kind, is_of_kind in kinds.items():
        by_total = rank_by_total(figures.filter(is_of_kind))
        if by_total.is_empty():
            continue
        if tables:
            tables.append(render(f"{kind} by total", by_total, SIDE_TABLE_ROWS))
            continue
        tables.append(render(f"{kind} by total", by_total, MAIN_TABLE_ROWS))
        by_p95 = rank_by_p95(figures.filter(is_of_kind))
        if not by_p95.is_empty():
            tables.append(render(f"{kind} by p95", by_p95, MAIN_TABLE_ROWS))

    untimed_figures = figures.filter(pl.col("total_ms").is_null()).sort("bytes", "events", descending=True, nulls_last=True)
    if not untimed_figures.is_empty():
        title = "Samples" if selection.is_of_samples else "Without a time, by bytes"
        tables.append(render(title, untimed_figures, SIDE_TABLE_ROWS if tables else MAIN_TABLE_ROWS))
    return tables


def _table_columns(figures: pl.DataFrame, baseline: Baseline, *, has_samples: bool) -> dict[str, Callable[[dict], str]]:
    """Name the columns of a table and how each reads its cell from a group's figures; the first one's title is the table's."""
    are_all_routes = (figures["area"] == "http.request").all()
    columns: dict[str, Callable[[dict], str]] = {
        "area": lambda figure: figure["area"],
        "name": lambda figure: figure["name"],
        "count": lambda figure: format_count(figure["events"]),
        "total": lambda figure: format_ms(figure["total_ms"]),
    }
    if baseline.is_equal_period:
        columns["+-total"] = lambda figure: format_change(figure["total_ms"], figure["earlier_total_ms"])
    columns |= {
        "p50": lambda figure: format_ms(figure["p50"]),
        "+-p50": lambda figure: format_change(figure["p50"], figure["earlier_p50"]),
        "p95": lambda figure: format_ms(figure["p95"]),
        "+-p95": lambda figure: format_change(figure["p95"], figure["earlier_p95"]),
        "bytes": lambda figure: format_bytes(figure["bytes"]),
        "+-bytes": lambda figure: format_change(figure["bytes_per_event"], figure["earlier_bytes_per_event"]),
    }
    if are_all_routes:
        columns["304"] = lambda figure: f"{figure['not_modified_share']:.0%}"
    if has_samples:
        columns["load"] = _load_mark
    return columns


def _sum_or_null(column: str) -> pl.Expr:
    """Sum a column; null, not 0, when no record has a value."""
    return pl.when(pl.col(column).count() > 0).then(pl.col(column).sum())


def _is_slow_under_load() -> pl.Expr:
    """Tell the groups whose p95 comes from the loaded machine: without those events it is much lower, or cannot be told."""
    has_unloaded_figure = pl.col("unloaded_events") >= MIN_EVENTS_FOR_PERCENTILES
    is_raised_by_load = pl.col("p95") >= SLOW_UNDER_LOAD_FACTOR * pl.col("unloaded_p95")
    loaded_events = pl.col("timed_events") - pl.col("unloaded_events")
    is_seen_only_under_load = loaded_events >= MIN_EVENTS_FOR_PERCENTILES
    is_slow = pl.when(has_unloaded_figure).then(is_raised_by_load).otherwise(is_seen_only_under_load)
    return is_slow.alias("is_slow_under_load")


def _load_mark(figure: dict) -> str:
    if not figure["is_slow_under_load"]:
        return ""
    if figure["unloaded_events"] < MIN_EVENTS_FOR_PERCENTILES:
        return "seen almost only under load"
    return f"mainly under load, else p95 {format_ms(figure['unloaded_p95'])}"


def _process_name(source: str) -> str:
    """Take the process from a raw file's name, `<process>-<pid>-<random>.jsonl`."""
    return source.rsplit("-", 2)[0]


def shown_of(shown: pl.DataFrame, found: pl.DataFrame) -> str:
    return f"{len(shown)}" if len(shown) == len(found) else f"{len(shown)} of {len(found)}"


if __name__ == "__main__":
    main()
