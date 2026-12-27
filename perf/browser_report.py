"""Answer what the user felt: `uv run python -m perf.report --browser`, in about 60 lines.

- Consumes the records the web page measures (areas `browser.*`) and the backend's `http.request`, through `perf/report.py`,
  whose selection, comparison and formats it uses
- Provides the report as text, and to the default report the table of the longest waits
- The split of a wait compares no clock of a browser with one of the server. It uses durations the browser measured, and
  intervals of server records among each other: all of them come from the clock of this one machine
- Work that wakes a thread's agent process (`commands` calls, the start steps of the Pi service) also runs behind an answer,
  under the trace of the interaction, without anyone waiting for it. It takes a share only when it lies within a request
"""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from itertools import pairwise
import math
from typing import NamedTuple

import polars as pl

from perf import store
from perf.report import (
    INTERACTION_AREA,
    SAMPLE_SCHEMA,
    Baseline,
    Selection,
    baseline_line,
    broken_lines_line,
    compare,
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
)

INTERACTION_ROWS = 12
ROUTE_ROWS = 8
SOCKET_ROWS = 5
SURFACE_ROWS = 7
INPUT_ROWS = 5
SCRIPTS_PER_SURFACE = 2

HTTP_AREA = "http.request"
ENGINE_CALL_AREAS = ("engine.call", "pi.call")
PROCESS_START_STEPS = ("process_spawn", "agent_ready")
# Records tell their end to the ms only, so work inside a request can seem to begin or end just outside it.
RECORD_PRECISION_MS = 1
SOCKET_AREA = "browser.socket"
CAUSES = ("user", "background", "unmarked")
PARTS = ("page", "network", "backend", "engine", "model")
PAGE_AGE_LIMITS_MINUTES = (30, 120, 480)
PAGE_AGE_LABELS = ("under 30 min", "30 min to 2 h", "2 to 8 h", "over 8 h")


class ServerRecord(NamedTuple):
    """What a server process did for an interaction: it ended at `end_ms` of the server's clock and took `ms`."""

    area: str
    source: str
    end_ms: float
    ms: float
    name: str = ""


@dataclass(frozen=True)
class WaitSplit:
    """Where the time of a wait went, in ms; the parts add up to it. `network` None: unknown, and contained in `page`."""

    page: float
    network: float | None
    backend: float
    engine: float
    model: float


class _Span(NamedTuple):
    start: float
    end: float
    part: str
    is_request: bool


class _Slice(NamedTuple):
    """A time in which the same server work was under way; `part` is the innermost of it."""

    start: float
    ms: float
    part: str
    is_in_request: bool


def browser_report(start: date, end: date, selection: Selection, against_commit: str | None = None) -> str:
    """Show the waits, traffic, smoothness and memory of the web page from `start` to `end`, both included."""
    records, baseline = select_records(start, end, selection, against_commit)
    records_of_every_name, _ = select_records(start, end, replace(selection, name=None), against_commit)
    interaction_baseline = replace(baseline, records=baseline.records.filter(_is_interaction()))

    sections = [
        *_interaction_section(records, interaction_baseline, start, end),
        *_traffic_section(count_traffic(records), _page_minutes(records_of_every_name)),
        *_smoothness_section(records),
        *_input_section(records),
        *_memory_section(records),
    ]
    if not sections:
        return no_records_text(start, end, f"the browser, {selection}")

    header = [
        f"What the user felt {range_text(start, end)}, {selection}",
        baseline_line(interaction_baseline, selection),
        broken_lines_line(start, end),
    ]
    return "\n\n".join(["\n".join(header), *sections])


def interaction_table(
    title: str, figures: pl.DataFrame, records: pl.LazyFrame, start: date, end: date, row_limit: int, *, has_sizes: bool = False
) -> str:
    """Render the interactions with the worst p95 and the shares of their time per part.

    `figures`: what `perf.report.compare` gives for the interactions among `records`.
    """
    ranked_figures = rank_by_p95(figures)
    shown_figures = ranked_figures.head(row_limit)
    shown_interactions = records.filter(_is_interaction() & pl.col("name").is_in(shown_figures["name"].to_list()))
    # A request can be written on the day before its interaction, which the page sends later.
    server_records = store.scan_records(start - timedelta(days=1), end)
    shares = _part_shares(split_interactions(shown_interactions, server_records))
    worst_sizes = _worst_sizes(shown_interactions)
    rows = shown_figures.join(shares, on="name", how="left", maintain_order="left").join(
        worst_sizes, on="name", how="left", maintain_order="left"
    )

    columns: dict[str, Callable[[dict], str]] = {
        "count": lambda row: format_count(row["events"]),
        "p50": lambda row: format_ms(row["p50"]),
        "p95": lambda row: format_ms(row["p95"]),
        "+-p95": lambda row: format_change(row["p95"], row["earlier_p95"]),
        **{part: lambda row, part=part: _format_share(row[part]) for part in PARTS},
    }
    if has_sizes:
        columns["worst size"] = lambda row: "-" if row["size"] is None else f"{row['size']}: {format_ms(row['size_p95'])}"
    return _render(f"{title} ({shown_of(shown_figures, ranked_figures)})", rows, columns)


def split_interactions(interactions: pl.LazyFrame, server_records: pl.LazyFrame) -> pl.DataFrame:
    """Split each wait among `PARTS`, with the server records of its trace: columns `name`, `ms` and the parts."""
    waits = interactions.select("name", "ms", "trace", _number("request_ms")).drop_nulls("ms").collect()
    records_by_trace = _server_records_by_trace(server_records, waits["trace"].drop_nulls().unique().to_list())
    rows = []
    for name, ms, trace, request_ms in waits.iter_rows():
        split = split_wait(ms, request_ms, records_by_trace.get(trace, []))
        rows.append((name, ms, *(getattr(split, part) for part in PARTS)))
    schema = pl.Schema({"name": pl.String, "ms": pl.Float64, **dict.fromkeys(PARTS, pl.Float64())})
    return pl.DataFrame(rows, schema=schema, orient="row")


def split_wait(ms: float, request_ms: float | None, server_records: Sequence[ServerRecord]) -> WaitSplit:
    """Split a wait of `ms`, of which requests were under way for `request_ms` (None: the browser did not tell)."""
    request_budget = math.inf if request_ms is None else min(request_ms, ms)
    slices = _until_paint(_slices(_spans(server_records)), ms, request_budget)
    requests_on_server = sum(piece.ms for piece in slices if piece.is_in_request)
    network = 0.0 if request_ms is None else max(0.0, request_budget - requests_on_server)

    # Work outside requests that finds no room beside them ended after the paint too.
    excess = sum(piece.ms for piece in slices) + network - ms
    slices = _cut_latest_outside_requests(slices, excess)

    part_ms = dict.fromkeys(PARTS, 0.0)
    for piece in slices:
        part_ms[piece.part] += piece.ms
    page = max(0.0, ms - network - sum(part_ms.values()))
    return WaitSplit(
        page=page,
        network=None if request_ms is None else network,
        backend=part_ms["backend"],
        engine=part_ms["engine"],
        model=part_ms["model"],
    )


def count_traffic(records: pl.LazyFrame) -> pl.DataFrame:
    """Count `events` and `bytes` per `area`, `name` (route or message type), `minute` and `cause`."""
    traffic_records = records.filter(pl.col("area").is_in([HTTP_AREA, SOCKET_AREA]))
    minute = pl.col("at").dt.truncate("1m").alias("minute")
    cause = _text("cause").fill_null("unmarked")
    counts = traffic_records.group_by("area", "name", minute, cause).agg(pl.col("count").sum().alias("events"), pl.col("bytes").sum())
    return counts.collect()


def _server_records_by_trace(server_records: pl.LazyFrame, traces: list[str]) -> dict[str, list[ServerRecord]]:
    is_of_server = ~pl.col("area").str.contains(r"^(?:browser|bench)\.")
    is_single_time = (pl.col("count") == 1) & pl.col("ms").is_not_null()
    end_ms = pl.col("at").dt.epoch("ms").cast(pl.Float64)
    found = server_records.filter(is_of_server & is_single_time & pl.col("trace").is_in(traces))
    records_by_trace: dict[str, list[ServerRecord]] = {}
    for trace, *fields in found.select("trace", "area", "source", end_ms, "ms", "name").collect().iter_rows():
        records_by_trace.setdefault(trace, []).append(ServerRecord(*fields))
    return records_by_trace


def _part_of(record: ServerRecord) -> str:
    """Name who did the work of a record. Both the backend and the Pi service record steps of `session`."""
    if record.area.startswith("model."):
        return "model"
    is_engine_step = record.area == "session" and record.source.startswith("pi-service-")
    return "engine" if is_engine_step or record.area in ENGINE_CALL_AREAS else "backend"


def _wakes_process(record: ServerRecord) -> bool:
    is_commands_call = record.area in ENGINE_CALL_AREAS and record.name == "commands"
    is_process_start_step = record.area == "session" and record.name in PROCESS_START_STEPS
    return is_commands_call or is_process_start_step


def _is_within(span: _Span, requests: Sequence[_Span]) -> bool:
    return any(
        request.start - RECORD_PRECISION_MS <= span.start and span.end <= request.end + RECORD_PRECISION_MS
        for request in requests
    )


def _spans(server_records: Sequence[ServerRecord]) -> list[_Span]:
    """Place the records on the server's clock, without the work no request waited for."""
    spans = []
    for record in server_records:
        is_request = record.area == HTTP_AREA
        start = _request_start(record, server_records) if is_request else record.end_ms - record.ms
        spans.append(_Span(start, record.end_ms, _part_of(record), is_request))
    requests = [span for span in spans if span.is_request]
    return [
        span
        for record, span in zip(server_records, spans, strict=True)
        if not _wakes_process(record) or _is_within(span, requests)
    ]


def _request_start(request: ServerRecord, server_records: Sequence[ServerRecord]) -> float:
    """Find when a request began: its `ms` leaves out the time it waited for models, which its process recorded apart."""
    model_waits = [
        (record.end_ms - record.ms, record.end_ms)
        for record in server_records
        if record.source == request.source and record.area.startswith("model.")
    ]
    start, own_ms_left = request.end_ms, request.ms
    for wait_start, wait_end in sorted(model_waits, key=lambda wait: wait[1], reverse=True):
        if wait_start >= start:
            continue
        own_ms_after_wait = max(0.0, start - wait_end)
        if own_ms_after_wait > own_ms_left:
            break
        own_ms_left -= own_ms_after_wait
        start = wait_start
    return start - own_ms_left


def _slices(spans: Sequence[_Span]) -> list[_Slice]:
    """Cut the time the spans cover, without its gaps, into slices of one part each: a model before the engine before the backend."""
    changes = sorted(
        [(span.start, 1, span) for span in spans] + [(span.end, -1, span) for span in spans],
        key=lambda change: change[0],
    )
    active_parts, active_requests = Counter[str](), 0
    slices = []
    for (time, step, span), (next_time, _, _) in pairwise(changes):
        active_parts[span.part] += step
        active_requests += step * span.is_request
        innermost_part = next((part for part in ("model", "engine", "backend") if active_parts[part] > 0), None)
        if innermost_part is not None and next_time > time:
            slices.append(_Slice(time, next_time - time, innermost_part, active_requests > 0))
    return slices


def _until_paint(slices: Sequence[_Slice], ms: float, request_budget: float) -> list[_Slice]:
    """Cut off what the server did after the paint.

    The paint came at the latest `ms` after the server began, and at the latest when the server had spent on requests
    all the time the browser saw requests under way before the paint.
    """
    kept: list[_Slice] = []
    if not slices:
        return kept
    latest_paint = slices[0].start + ms
    for piece in slices:
        kept_ms = min(piece.ms, latest_paint - piece.start)
        if piece.is_in_request:
            kept_ms = min(kept_ms, request_budget)
            request_budget -= kept_ms
        if kept_ms > 0:
            kept.append(piece._replace(ms=kept_ms))
        if kept_ms < piece.ms:
            break
    return kept


def _cut_latest_outside_requests(slices: Sequence[_Slice], excess_ms: float) -> list[_Slice]:
    kept = []
    for piece in reversed(slices):
        cut_ms = 0.0 if piece.is_in_request else min(piece.ms, max(0.0, excess_ms))
        excess_ms -= cut_ms
        kept.append(piece._replace(ms=piece.ms - cut_ms))
    return kept[::-1]


def _part_shares(splits: pl.DataFrame) -> pl.DataFrame:
    """Reduce the splits to each part's share of an interaction's whole time, null where the part is unknown."""
    shares = [pl.when(pl.col(part).count() > 0).then(pl.col(part).sum() / pl.col("ms").sum()).alias(part) for part in PARTS]
    return splits.group_by("name").agg(shares)


def _worst_sizes(interactions: pl.LazyFrame) -> pl.DataFrame:
    """Find the size class with the worst p95 of each interaction: columns `name`, `size`, `size_p95`."""
    sized_interactions = interactions.with_columns(_text("size")).drop_nulls(["size", "ms"])
    figures = sized_interactions.group_by("name", "size").agg(*_time_figures()).collect()
    worst_sizes = rank_by_p95(figures).unique("name", keep="first", maintain_order=True)
    return worst_sizes.select("name", "size", pl.col("p95").alias("size_p95"))


def _interaction_section(records: pl.LazyFrame, baseline: Baseline, start: date, end: date) -> list[str]:
    no_samples = pl.DataFrame(schema=SAMPLE_SCHEMA)
    interactions = measure_groups(records.filter(_is_interaction()), no_samples)
    if interactions.is_empty():
        return []
    figures = compare(interactions, measure_groups(baseline.records, no_samples))
    table = interaction_table("Waits by p95", figures, records, start, end, INTERACTION_ROWS, has_sizes=True)
    legend = "Page to model: shares of the whole time, together 100 %; network `-`: not told by the browser, contained in page"
    return [f"{table}\n{legend}"]


def _page_minutes(records: pl.LazyFrame) -> pl.Series:
    """Return the minutes in which a page was open: it marked a request or received a message over a socket."""
    traffic = count_traffic(records)
    return traffic.filter(pl.col("cause") != "unmarked")["minute"].unique()


def _traffic_section(traffic: pl.DataFrame, page_minutes: pl.Series) -> list[str]:
    """Render the traffic while a page was open: at other times only programs call the backend."""
    page_traffic = traffic.filter(pl.col("minute").is_in(page_minutes.to_list()))
    routes = page_traffic.filter(pl.col("area") == HTTP_AREA)
    sockets = page_traffic.filter(pl.col("area") == SOCKET_AREA)
    minute_count = len(page_minutes)
    tables = []
    if not routes.is_empty():
        title = f"Requests a minute, minutes with a page open: {minute_count:,}"
        tables.append(_traffic_table(title, routes, minute_count, "events", ROUTE_ROWS))
    if not sockets.is_empty():
        tables.append(_traffic_table("Socket messages a minute, by bytes", sockets, minute_count, "bytes", SOCKET_ROWS))
    return tables


def _traffic_table(title: str, traffic: pl.DataFrame, minute_count: int, ranked_by: str, row_limit: int) -> str:
    events_by_cause = [pl.col("events").filter(pl.col("cause") == cause).sum().alias(cause) for cause in CAUSES]
    minutes = traffic.group_by("name", "minute").agg(pl.col("events", "bytes").sum(), *events_by_cause)
    routes = minutes.group_by("name").agg(
        pl.col("events", "bytes", *CAUSES).sum(),
        pl.col("events").max().alias("busiest_minute"),
    )
    ranked_routes = routes.sort(ranked_by, "name", descending=[True, False])
    shown_routes = ranked_routes.head(row_limit)
    columns: dict[str, Callable[[dict], str]] = {
        "count": lambda row: format_count(row["events"]),
        **{cause: lambda row, cause=cause: f"{row[cause] / minute_count:,.2f}" for cause in CAUSES},
        "busiest minute": lambda row: format_count(row["busiest_minute"]),
        "bytes a minute": lambda row: format_bytes(row["bytes"] / minute_count),
        "bytes": lambda row: format_bytes(row["bytes"]),
    }
    return _render(f"{title} ({shown_of(shown_routes, ranked_routes)})", shown_routes, columns)


def _smoothness_section(records: pl.LazyFrame) -> list[str]:
    """Render per surface its long frames with the scripts behind them, and the frames dropped in streams and scrolls."""
    long_frames = records.filter(pl.col("area") == "browser.long_frame").with_columns(
        _text("surface"), _text("script"), _text("function"), _number("blocking_ms")
    )
    figures = long_frames.group_by("surface").agg(*_time_figures(), pl.col("blocking_ms").sum())
    surfaces = figures.join(_dropped_shares(records), on="surface", how="full", coalesce=True).collect()
    if surfaces.is_empty():
        return []

    scripts_by_surface = _worst_scripts(long_frames)
    ranked_surfaces = surfaces.rename({"surface": "name"}).sort("blocking_ms", descending=True, nulls_last=True)
    shown_surfaces = ranked_surfaces.head(SURFACE_ROWS)
    columns: dict[str, Callable[[dict], str]] = {
        "long frames": lambda row: format_count(row["timed_events"] or 0),
        "p95": lambda row: format_ms(row["p95"]),
        "blocked": lambda row: format_ms(row["blocking_ms"]),
        "stream dropped": lambda row: _format_share(row["stream"]),
        "scroll dropped": lambda row: _format_share(row["scroll"]),
        "worst scripts, by time of their frames": lambda row: scripts_by_surface.get(row["name"], ""),
    }
    title = f"Smoothness ({shown_of(shown_surfaces, ranked_surfaces)} surfaces)"
    return [_render(title, shown_surfaces, columns, is_last_left_aligned=True)]


def _dropped_shares(records: pl.LazyFrame) -> pl.LazyFrame:
    """Return per surface which share of the display's frames got no new picture, while streaming and while scrolling."""
    frames = records.filter(pl.col("area") == "browser.frames").with_columns(_text("surface"), _number("frames"), _number("dropped"))

    def dropped_share(name: str) -> pl.Expr:
        is_of_kind = pl.col("name") == name
        dropped = pl.col("dropped").filter(is_of_kind).sum()
        display_frames = dropped + pl.col("frames").filter(is_of_kind).sum()
        return pl.when(display_frames > 0).then(dropped / display_frames).alias(name)

    return frames.group_by("surface").agg(dropped_share("stream"), dropped_share("scroll"))


def _worst_scripts(long_frames: pl.LazyFrame) -> dict[str, str]:
    scripts = long_frames.drop_nulls("script").group_by("surface", "script", "function").agg(pl.col("ms").sum())
    texts_by_surface: dict[str, list[str]] = {}
    for surface, script, function, ms in scripts.sort("ms", descending=True).collect().iter_rows():
        name = script if function is None else f"{script} {function}"
        texts_by_surface.setdefault(surface, []).append(f"{name} {format_ms(ms)}")
    return {surface: ", ".join(texts[:SCRIPTS_PER_SURFACE]) for surface, texts in texts_by_surface.items()}


def _input_section(records: pl.LazyFrame) -> list[str]:
    slow_inputs = records.filter(pl.col("area") == "browser.slow_input").with_columns(
        _text("surface"), _number("input_delay_ms"), _number("processing_ms")
    )
    figures = slow_inputs.group_by("name", "surface").agg(*_time_figures(), pl.col("input_delay_ms", "processing_ms").quantile(0.95))
    ranked_inputs = rank_by_p95(figures.collect())
    if ranked_inputs.is_empty():
        return []
    shown_inputs = ranked_inputs.head(INPUT_ROWS)
    columns: dict[str, Callable[[dict], str]] = {
        "surface": lambda row: row["surface"] or "-",
        "count": lambda row: format_count(row["timed_events"]),
        "p95": lambda row: format_ms(row["p95"]),
        "p95 of delay": lambda row: format_ms(row["input_delay_ms"]),
        "p95 of processing": lambda row: format_ms(row["processing_ms"]),
    }
    return [_render(f"Slow inputs ({shown_of(shown_inputs, ranked_inputs)})", shown_inputs, columns)]


def _memory_section(records: pl.LazyFrame) -> list[str]:
    age = pl.col("page_age_minutes").cut(PAGE_AGE_LIMITS_MINUTES, labels=PAGE_AGE_LABELS, left_closed=True)
    samples = records.filter(pl.col("area") == "browser.memory").with_columns(_number("page_age_minutes"), _number("dom_nodes"))
    ages = (
        samples.drop_nulls("page_age_minutes")
        .group_by(age.cast(pl.String).alias("name"))
        .agg(
            pl.len().alias("samples"),
            pl.col("page_age_minutes").min().alias("youngest"),
            pl.col("bytes", "dom_nodes").median().name.suffix("_p50"),
            pl.col("bytes", "dom_nodes").max().name.suffix("_max"),
        )
    )
    rows = ages.sort("youngest").collect()
    if rows.is_empty():
        return []

    def format_nodes(nodes: float | None) -> str:
        return "-" if nodes is None else f"{nodes:,.0f}"

    columns: dict[str, Callable[[dict], str]] = {
        "samples": lambda row: format_count(row["samples"]),
        "heap p50": lambda row: format_bytes(row["bytes_p50"]),
        "heap max": lambda row: format_bytes(row["bytes_max"]),
        "DOM nodes p50": lambda row: format_nodes(row["dom_nodes_p50"]),
        "DOM nodes max": lambda row: format_nodes(row["dom_nodes_max"]),
    }
    return [_render("Memory by age of the page", rows, columns)]


def _render(title: str, rows: pl.DataFrame, columns: dict[str, Callable[[dict], str]], *, is_last_left_aligned: bool = False) -> str:
    """Render rows as a table whose first column is their `name`, under the table's title."""
    cells = [[row["name"] or "-", *(cell(row) for cell in columns.values())] for row in rows.iter_rows(named=True)]
    left_aligned = {0, len(columns)} if is_last_left_aligned else {0}
    return "\n".join(format_table([title, *columns], cells, left_aligned))


def _is_interaction() -> pl.Expr:
    return pl.col("area") == INTERACTION_AREA


def _time_figures() -> list[pl.Expr]:
    """The columns `rank_by_p95` ranks by."""
    return [pl.col("ms").count().alias("timed_events"), pl.col("ms").quantile(0.95).alias("p95")]


def _text(key: str) -> pl.Expr:
    return pl.col("detail").str.json_path_match(f"$.{key}").alias(key)


def _number(key: str) -> pl.Expr:
    return _text(key).cast(pl.Float64, strict=False)


def _format_share(share: float | None) -> str:
    return "-" if share is None else f"{share:.0%}"
