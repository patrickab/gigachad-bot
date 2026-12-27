"""Follow one figure over time and name the commits where it jumped: `uv run python -m perf.follow --area A --name N`.

- Consumes the day summaries of `perf/store.py`, so months are read without their single records
- Provides one line per day or week as text, with the formats of `perf/report.py`
- Without `--instance` previews and agents' browsers are left out, as in the report
- A summary holds one percentile per day, instance and commit. Several of them are averaged, weighted by their count:
  close to the real percentile, not equal to it
- `count`, `bytes` and `total` are sums over a period; `bytes-per-event` does not grow with how often something happened
"""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import polars as pl

from perf import store
from perf.report import (
    MIN_EVENTS_FOR_PERCENTILES,
    add_range_arguments,
    complete_range,
    format_bytes,
    format_change,
    format_count,
    format_ms,
    format_table,
    instance_text,
    is_of_instance,
    no_records_text,
)

DEFAULT_DAYS = 30
MAX_DAYS_SHOWN_SINGLY = 31
JUMP_FACTOR = 1.3
MAX_COMMITS_NAMED = 3

PERCENTILES = ("p50", "p95", "p99")
SUMS = ("count", "bytes", "total")
FORMATS: dict[str, Callable[[float | None], str]] = {
    "p50": format_ms,
    "p95": format_ms,
    "p99": format_ms,
    "count": format_count,
    "bytes": format_bytes,
    "total": format_ms,
    "bytes-per-event": format_bytes,
}


@dataclass(frozen=True)
class Period:
    """The figure on one day or in one week, which `summaries` make up.

    `is_complete` is False when it is not over, reaches beyond the range, or records began only within it.
    """

    start: date
    value: float | None
    events: int
    is_complete: bool
    summaries: pl.DataFrame


@dataclass(frozen=True)
class Step:
    """A period beside the one before it. `jump_commits`: None without a jump, empty when no new commit explains it."""

    period: Period
    previous: Period | None
    jump_commits: list[str] | None


def main(arguments: Sequence[str] | None = None) -> None:
    options = _parse_arguments(arguments)
    is_asked = (pl.col("area") == options.area) & (pl.col("name") == options.name) & is_of_instance(options.instance)
    subject = f"{options.area} {options.name}, {instance_text(options.instance)}"

    summaries = store.scan_summary(options.start, options.end).filter(is_asked).collect()
    if summaries.is_empty():
        print(no_records_text(options.start, options.end, subject))
        return

    steps = follow_figure(summaries, options.figure, by_week=options.by == "week", end=options.end)
    print(f"{options.figure} of {subject}, per {options.by}, {options.start} to {options.end} (UTC)")
    print("\n".join(_step_table(steps, options.figure, options.by)))


def follow_figure(summaries: pl.DataFrame, figure: str, *, by_week: bool, end: date) -> list[Step]:
    """Reduce the summaries of one area and name to the figure per day or week that has any, and find its jumps."""
    periods = _periods_of(summaries, figure, by_week=by_week, end=end)
    first_starts: dict[str, date] = {}
    for period in periods:
        for commit in period.summaries["commit"].unique():
            first_starts.setdefault(commit, period.start)

    steps: list[Step] = []
    for previous, period in zip([None, *periods], periods, strict=False):
        jump_commits = None
        if previous is not None and _is_jump(previous, period, figure):
            jump_commits = _commits_behind_jump(previous, period, first_starts, figure)
        steps.append(Step(period, previous, jump_commits))
    return steps


def _periods_of(summaries: pl.DataFrame, figure: str, *, by_week: bool, end: date) -> list[Period]:
    period_length = timedelta(days=7 if by_week else 1)
    first_day = summaries.select(pl.col("date").min()).item()
    last_finished_day = min(end, datetime.now(UTC).date() - timedelta(days=1))
    start_of_period = pl.col("date").dt.truncate("1w" if by_week else "1d").alias("period_start")
    periods = summaries.with_columns(start_of_period).partition_by("period_start", as_dict=True)
    return [
        Period(
            start=start,
            value=_figure_of(period_summaries, figure),
            events=_sum_of(period_summaries, "count"),
            is_complete=first_day <= start and start + period_length <= last_finished_day + timedelta(days=1),
            summaries=period_summaries,
        )
        for (start,), period_summaries in sorted(periods.items(), key=lambda item: item[0])
    ]


def _figure_of(summaries: pl.DataFrame, figure: str) -> float | None:
    if figure == "bytes-per-event":
        event_count = _sum_of(summaries, "count")
        return _sum_of(summaries, "bytes") / event_count or None if event_count else None
    if figure in SUMS:
        # A summary holds 0 where no record had a value.
        return _sum_of(summaries, "total_ms" if figure == "total" else figure) or None
    timed_summaries = summaries.drop_nulls(figure)
    weighted_mean = (pl.col(figure) * pl.col("count")).sum() / pl.col("count").sum()
    return None if timed_summaries.is_empty() else timed_summaries.select(weighted_mean).item()


def _sum_of(summaries: pl.DataFrame, column: str) -> int:
    return summaries.select(pl.col(column).sum()).item()


def _is_jump(previous: Period, period: Period, figure: str) -> bool:
    """Tell a real jump from too few events, and for a sum from a period only partly covered."""
    if figure in PERCENTILES:
        is_comparable = min(previous.events, period.events) >= MIN_EVENTS_FOR_PERCENTILES
    elif figure in SUMS:
        is_comparable = previous.is_complete and period.is_complete
    else:
        is_comparable = True
    return is_comparable and _jump_direction(previous.value, period.value) != 0


def _jump_direction(old: float | None, new: float | None) -> int:
    """Return 1 for a jump up, -1 for one down, 0 for none."""
    if not old or not new:
        return 0
    if new >= old * JUMP_FACTOR:
        return 1
    return -1 if new <= old / JUMP_FACTOR else 0


def _commits_behind_jump(previous: Period, period: Period, first_starts: dict[str, date], figure: str) -> list[str]:
    """Return the new commits that explain the jump, sorted.

    - A sum depends on how long a commit ran: every commit first seen in the period counts
    - A percentile or bytes per event: the commits whose own one jumped the same way against the other commits before.
      One first seen in the previous period counts too, as it may have arrived there so late that the effect shows only now
    """
    commits = period.summaries["commit"].unique().sort().to_list()
    if figure in SUMS:
        return [commit for commit in commits if first_starts[commit] == period.start]

    direction = _jump_direction(previous.value, period.value)

    def is_behind_jump(commit: str) -> bool:
        own_value = _figure_of(period.summaries.filter(pl.col("commit") == commit), figure)
        value_of_others_before = _figure_of(previous.summaries.filter(pl.col("commit") != commit), figure)
        return _jump_direction(value_of_others_before, own_value) == direction

    return [commit for commit in commits if first_starts[commit] >= previous.start and is_behind_jump(commit)]


def _step_table(steps: list[Step], figure: str, period_name: str) -> list[str]:
    rows = []
    for step in steps:
        previous_value = step.previous.value if step.previous else None
        rows.append(
            [
                step.period.start.isoformat(),
                FORMATS[figure](step.period.value),
                format_change(step.period.value, previous_value),
                format_count(step.period.events),
                _step_remark(step),
            ]
        )
    return format_table([period_name, figure, "change", "count", ""], rows, left_aligned={0, 4})


def _step_remark(step: Step) -> str:
    remarks = [] if step.period.is_complete else ["only partly covered"]
    if step.jump_commits is not None:
        remarks.append(f"JUMP {_commit_text(step.jump_commits)}")
    return "; ".join(remarks)


def _commit_text(commits: list[str]) -> str:
    if not commits:
        return "with no new commit behind it: the load, the data or the use changed"
    omitted_count = len(commits) - MAX_COMMITS_NAMED
    rest = f" and {omitted_count} more" if omitted_count > 0 else ""
    return f"with commit {', '.join(commits[:MAX_COMMITS_NAMED])}{rest}"


def _parse_arguments(arguments: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="perf.follow", description="One figure over time, with the commits where it jumped.")
    parser.add_argument("--area", required=True, help="exact, as perf.report prints it, e.g. http.request")
    parser.add_argument("--name", required=True, help="exact, as perf.report prints it")
    parser.add_argument("--figure", choices=FORMATS, default="p95")
    parser.add_argument("--by", choices=["day", "week"], help=f"default day, week beyond {MAX_DAYS_SHOWN_SINGLY} days")
    add_range_arguments(parser, DEFAULT_DAYS)
    options = parser.parse_args(arguments)
    complete_range(parser, options, DEFAULT_DAYS)

    day_count = (options.end - options.start).days + 1
    options.by = options.by or ("week" if day_count > MAX_DAYS_SHOWN_SINGLY else "day")
    if options.by == "week":
        # A week cut at its start would look like a fall of every sum.
        options.start -= timedelta(days=options.start.weekday())
    return options


if __name__ == "__main__":
    main()
