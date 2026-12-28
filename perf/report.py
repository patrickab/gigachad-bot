"""Answer where the app's time goes: `uv run python -m perf.report` ranks what took the most time among the recorded events.

`--trace` shows the records of one action; `--at`, `--slowest` and `--browser` are reports of their own.
"""

import argparse
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
import os
from pathlib import Path
import socket

import polars as pl

from perf import store
from perf.browser_report import browser_report, interaction_table
from perf.moment_report import machine_line, moment_report, slowest_report
from perf.report_parts import (
    INTERACTION_AREA,
    MACHINE_SAMPLE_AREA,
    MIN_EVENTS_FOR_PERCENTILES,
    READER_ZONE,
    SAMPLE_REACH,
    SAMPLE_SCHEMA,
    Baseline,
    Selection,
    add_range_arguments,
    baseline_line,
    broken_lines_line,
    clock_text,
    compare,
    complete_range,
    format_bytes,
    format_change,
    format_count,
    format_ms,
    format_table,
    measure_groups,
    no_records_text,
    range_text,
    rank_by_p95,
    select_records,
    shown_of,
    start_of_day,
)

DEFAULT_DAYS = 7

MAIN_TABLE_ROWS = 6
SIDE_TABLE_ROWS = 3
TRACE_ROWS = 35

LOADED_STALLED_SHARE = 0.3


def main(arguments: Sequence[str] | None = None) -> None:
    options = _parse_arguments(arguments)
    is_every_instance = options.trace is not None or options.moment is not None
    selection = Selection(options.area, options.name, options.instance, is_every_instance)
    if options.trace is not None:
        print(trace_report(options.start, options.end, selection, options.trace))
    elif options.moment is not None:
        print(moment_report(options.moment, selection))
    elif options.slowest:
        print(slowest_report(options.start, options.end, selection))
    elif options.browser:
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
    """Read when this machine was loaded: `at`, `is_loaded`, oldest first; empty where no sampler ran."""
    day_after = end + timedelta(days=1)
    # The sample of the last events lies in the day after `end`.
    range_start, range_end = start_of_day(start), start_of_day(day_after) + SAMPLE_REACH
    stalled_shares = pl.concat([_recorded_stalled_shares(start, day_after), _factory_stalled_shares(start, day_after)])
    is_loaded = (pl.col("cpu_stalled_share") >= LOADED_STALLED_SHARE).alias("is_loaded")
    samples = stalled_shares.drop_nulls().filter(pl.col("at").is_between(range_start, range_end))
    return samples.select("at", is_loaded).sort("at")


def _recorded_stalled_shares(start: date, end: date) -> pl.DataFrame:
    samples = store.scan_records(start, end).filter(pl.col("area") == MACHINE_SAMPLE_AREA)
    stalled_share = pl.col("detail").str.json_path_match("$.cpu_stalled_share").cast(pl.Float64, strict=False)
    return samples.select("at", stalled_share.alias("cpu_stalled_share")).collect()


def _factory_stalled_shares(start: date, end: date) -> pl.DataFrame:
    # The only samples of days without `sample.machine` records, written by
    # `packages/agent-factory/src/base/machine-sampler.ts`.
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


def _machine_lines(samples: pl.DataFrame) -> list[str]:
    if samples.is_empty():
        return ["Machine: no samples in this range, so slowness under load is not told apart"]
    loaded_share = samples.select(pl.col("is_loaded").mean()).item()
    return [
        f"Machine: loaded in {loaded_share:.0%} of {len(samples):,} samples, "
        f"i.e. work waited for a core at least {LOADED_STALLED_SHARE:.0%} of the time"
    ]


def _rank_by_total(figures: pl.DataFrame) -> pl.DataFrame:
    return figures.drop_nulls("total_ms").sort("total_ms", descending=True)


def _longest_waits(interactions: pl.DataFrame, records: pl.LazyFrame, start: date, end: date) -> list[str]:
    """Render the interactions the user waited for longest, nothing when none was recorded."""
    if interactions.is_empty():
        return []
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
        by_total = _rank_by_total(figures.filter(is_of_kind))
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


def _load_mark(figure: dict) -> str:
    if not figure["is_slow_under_load"]:
        return ""
    if figure["unloaded_events"] < MIN_EVENTS_FOR_PERCENTILES:
        return "seen almost only under load"
    return f"mainly under load, else p95 {format_ms(figure['unloaded_p95'])}"


def _process_name(source: str) -> str:
    """Take the process from a raw file's name, `<process>-<pid>-<random>.jsonl`."""
    return source.rsplit("-", 2)[0]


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


if __name__ == "__main__":
    main()
