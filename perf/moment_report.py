"""Answer what the machine was doing at a time: `--at`, `--slowest` and the machine's line of `--trace` of `perf.report`.

- Consumes the samples `sample.machine`, `sample.agents` and `sample.loop` and the timed events, through `perf/store.py`,
  with the selection and formats of `perf/report.py`, which imports this module only where it is used
- Provides the two reports and the line as text
- A sample tells of the interval that ends at its `at`: a time belongs to the first sample at or after it, at most
  `SAMPLE_REACH` later. Without one the report says so
- Different processes sample the machine and the agents, up to 10 s apart: their agents are joined by id, and an agent that
  only one of them names is shown with what is known
- A figure a sample lacks could not be read: it is shown as `-`, never as 0
"""

from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
import json

import polars as pl

from perf import store
from perf.report import (
    MACHINE_SAMPLE_AREA,
    SAMPLE_AREA,
    SAMPLE_REACH,
    Selection,
    broken_lines_line,
    clock_text,
    format_bytes,
    format_count,
    format_ms,
    format_table,
    no_records_text,
    range_text,
    shown_of,
)

SLOWEST_ROWS = 20
EVENT_ROWS_AT_MOMENT = 15
BUSIEST_KINDS_NAMED = 2
REACH_SECONDS = int(SAMPLE_REACH.total_seconds())

STATES_FOR_READERS = {
    "waiting": "waiting for the model",
    "thinking": "streaming",
    "writing": "streaming",
    "calling": "streaming",
    "tools": "tool running",
}
STALLED_SHARES = {
    "cpu stalled": "cpu_stalled_share",
    "memory stalled": "memory_stalled_share",
    "io stalled": "io_stalled_share",
}
EVENT_COLUMNS = ("ended", "time", "area", "name", "instance", "trace")
ENDED_COMMANDS_NOTE = (
    "A command that ended between two samples counts for the kind that waited for it; "
    "the backend's own are under the areas child.git and child.factory"
)


def moment_report(moment: datetime, selection: Selection) -> str:
    """Show the machine, its processes, agents and event loops at a moment, and the slowest events around it."""
    samples = _read_samples([moment])
    events = _events_around(moment, selection)
    if samples.is_empty() and events.is_empty():
        return no_records_text(moment.date(), moment.date(), f"{clock_text(moment)}, {selection}")

    header = [
        f"What ran at {clock_text(moment)} (clock times are Europe/Berlin)",
        *_machine_header(_first_sample(samples, MACHINE_SAMPLE_AREA, moment)),
    ]
    machine_detail = _machine_detail(samples, moment) or {}
    sections = [
        _process_kinds_section(machine_detail),
        _busiest_outside_section(machine_detail),
        _agents_section(machine_detail, _agent_states(samples)),
        _loop_section(samples),
        _events_section(events, selection),
    ]
    return "\n\n".join(["\n".join(header), *sections])


def slowest_report(start: date, end: date, selection: Selection) -> str:
    """List the slowest single events from `start` to `end`, both included, each with the machine's state at its end."""
    records = store.scan_records(start, end).filter(selection.matches() & _is_timed_event())
    events = records.select("at", "ms", "area", "name", "instance", "trace").collect()
    if events.is_empty():
        return no_records_text(start, end, f"single timed events, {selection}")

    slowest_events = events.sort("ms", descending=True).head(SLOWEST_ROWS)
    samples = _read_samples(slowest_events["at"].to_list())
    machine_states = [_machine_state(_machine_detail(samples, ended_at)) for ended_at in slowest_events["at"]]
    header = [
        f"Slowest events {range_text(start, end)}, {selection}: {shown_of(slowest_events, events)}",
        f"Beside each the machine in the about 10 s around its end; `no sample`: none within {REACH_SECONDS} s after it",
        broken_lines_line(start, end),
    ]
    rows = [
        [*_event_cells(event), *state.values()]
        for event, state in zip(slowest_events.iter_rows(named=True), machine_states, strict=True)
    ]
    columns = [*EVENT_COLUMNS, *machine_states[0]]
    return "\n".join([*header, "", *format_table(columns, rows, left_aligned={0, 2, 3, 4, 5, len(columns) - 1})])


def machine_line(occasion: str, moment: datetime) -> str:
    """Tell the machine's state at a moment in one line; `occasion` says what the moment is."""
    prefix = f"Machine {occasion}, {clock_text(moment)}"
    detail = _machine_detail(_read_samples([moment]), moment)
    if detail is None:
        return f"{prefix}: no sample within {REACH_SECONDS} s after it"
    return f"{prefix}: {', '.join(f'{name} {value}' for name, value in _machine_state(detail).items())}"


def _read_samples(moments: Sequence[datetime]) -> pl.DataFrame:
    """Read the samples of all areas that lie at most `SAMPLE_REACH` after one of the moments, oldest first."""
    is_in_reach = pl.any_horizontal(pl.col("at").is_between(moment, moment + SAMPLE_REACH) for moment in moments)
    is_sample = pl.col("area").str.starts_with(f"{SAMPLE_AREA}.")
    # A record of the last seconds before midnight, and what follows it, lies in the next day's files.
    records = store.scan_records(min(moments).date(), max(moments).date() + timedelta(days=1))
    return records.filter(is_sample & is_in_reach).sort("at").collect()


def _first_sample(samples: pl.DataFrame, area: str, moment: datetime) -> dict | None:
    """Return the sample whose interval contains the moment, or None."""
    is_in_reach = pl.col("at").is_between(moment, moment + SAMPLE_REACH)
    found = samples.filter((pl.col("area") == area) & is_in_reach & pl.col("detail").is_not_null())
    return found.row(0, named=True) if len(found) else None


def _machine_detail(samples: pl.DataFrame, moment: datetime) -> dict | None:
    sample = _first_sample(samples, MACHINE_SAMPLE_AREA, moment)
    return None if sample is None else json.loads(sample["detail"])


def _first_details_per_process(samples: pl.DataFrame, area: str) -> list[dict]:
    """Return of each process its first sample of the area, with the columns of the record beside those of its detail."""
    first_samples = samples.filter(pl.col("area") == area).drop_nulls("detail").unique("source", keep="first", maintain_order=True)
    return [sample | json.loads(sample["detail"]) for sample in first_samples.iter_rows(named=True)]


def _machine_state(detail: dict | None) -> dict[str, str]:
    """Reduce a machine sample to a few named cells, the busiest kinds of processes last."""
    if detail is None:
        return {"cpu": "-", **dict.fromkeys(STALLED_SHARES, "-"), "busiest": "no sample"}
    by_cpu = sorted(detail.get("kinds", []), key=lambda kind: kind.get("cpu_ms", 0), reverse=True)
    busiest_kinds = [f"{kind['kind']} {_cores_text(kind, detail)}" for kind in by_cpu[:BUSIEST_KINDS_NAMED]]
    return {
        "cpu": _busy_share_text(detail),
        **{column: _figure(detail, key, _format_share) for column, key in STALLED_SHARES.items()},
        "busiest": " + ".join(busiest_kinds) or "-",
    }


def _machine_header(sample: dict | None) -> list[str]:
    if sample is None:
        return [f"Machine: no sample within {REACH_SECONDS} s after it"]
    detail = json.loads(sample["detail"])

    def size(key: str) -> str:
        return _figure(detail, key, format_bytes)

    stalled = {column: _figure(detail, key, _format_share) for column, key in STALLED_SHARES.items()}
    return [
        f"Machine sample of the {_figure(detail, 'interval_ms', format_ms)} up to {clock_text(sample['at'])}; "
        "stalled: share of that time in which work waited for it",
        f"CPU: {_busy_share_text(detail)} of {_figure(detail, 'cores', str)} cores busy, stalled {stalled['cpu stalled']}, "
        f"load {_figure(detail, 'load_1m', '{:.1f}'.format)}",
        f"Memory: {size('memory_available_bytes')} of {size('memory_total_bytes')} available, stalled {stalled['memory stalled']}, "
        f"swap used {size('swap_used_bytes')}, swapped in {size('swap_in_bytes')}, out {size('swap_out_bytes')}",
        f"Disk: read {size('disk_read_bytes')}, written {size('disk_write_bytes')}, stalled {stalled['io stalled']}",
    ]


def _process_kinds_section(machine_detail: dict) -> str:
    columns: dict[str, Callable[[dict], str]] = {
        "kind": lambda kind: kind["kind"],
        **_process_columns(machine_detail),
        "read": lambda kind: _figure(kind, "read_bytes", format_bytes),
        "written": lambda kind: _figure(kind, "write_bytes", format_bytes),
        "read with cache": lambda kind: _figure(kind, "read_call_bytes", format_bytes),
    }
    table = _section("Processes by kind", _by_cpu(machine_detail.get("kinds", [])), columns, left_aligned={0})
    return f"{table}\n{ENDED_COMMANDS_NOTE}"


def _busiest_outside_section(machine_detail: dict) -> str:
    columns = {"program": lambda program: program["program"], **_process_columns(machine_detail)}
    programs = _by_cpu(machine_detail.get("busiest_outside", []))
    return _section("Busiest programs outside the app", programs, columns, left_aligned={0})


def _process_columns(machine_detail: dict) -> dict[str, Callable[[dict], str]]:
    return {
        "processes": lambda group: _figure(group, "processes", format_count),
        "cpu": lambda group: _cores_text(group, machine_detail),
        "memory": lambda group: _figure(group, "rss_bytes", format_bytes),
    }


def _agents_section(machine_detail: dict, states: dict[str, str]) -> str:
    """Render the agents that the machine's sample or a Pi service names."""
    sampled_agents = _by_cpu(machine_detail.get("agents", []))
    sampled_ids = {agent.get("id") for agent in sampled_agents}
    agents = sampled_agents + [{"id": agent_id} for agent_id in states if agent_id not in sampled_ids]
    columns: dict[str, Callable[[dict], str]] = {
        "id": lambda agent: agent.get("id", "-"),
        "role": lambda agent: agent.get("role", "-"),
        "state": lambda agent: states.get(agent.get("id"), "-"),
        "cpu": lambda agent: _cores_text(agent, machine_detail),
        "memory": lambda agent: _figure(agent, "rss_bytes", format_bytes),
    }
    return _section("Agents", agents, columns, left_aligned={0, 1, 2})


def _agent_states(samples: pl.DataFrame) -> dict[str, str]:
    """Map each agent's id to its state, the earlier one when a service that restarted named it twice."""
    states: dict[str, str] = {}
    for detail in _first_details_per_process(samples, "sample.agents"):
        for agent in detail["agents"]:
            states.setdefault(agent["id"], STATES_FOR_READERS.get(agent["state"], agent["state"]))
    return states


def _loop_section(samples: pl.DataFrame) -> str:
    loops = sorted(_first_details_per_process(samples, "sample.loop"), key=lambda loop: loop.get("max_lag_ms", 0), reverse=True)
    columns: dict[str, Callable[[dict], str]] = {
        "process": lambda loop: loop["name"],
        "instance": lambda loop: loop["instance"] or "-",
        "longest": lambda loop: _figure(loop, "max_lag_ms", format_ms),
        "mean": lambda loop: _figure(loop, "mean_lag_ms", format_ms),
    }
    return _section("Lag of the event loops", loops, columns, left_aligned={0, 1})


def _events_around(moment: datetime, selection: Selection) -> pl.DataFrame:
    """Read the events that ran at some time within `SAMPLE_REACH` before or after the moment, slowest first."""
    started_at = pl.col("at") - pl.duration(microseconds=pl.col("ms") * 1000)
    is_around = (pl.col("at") >= moment - SAMPLE_REACH) & (started_at <= moment + SAMPLE_REACH)
    # An event is written when it ends: one that ran at the moment can lie in the next day's files.
    records = store.scan_records((moment - SAMPLE_REACH).date(), moment.date() + timedelta(days=1))
    return records.filter(selection.matches() & _is_timed_event() & is_around).sort("ms", descending=True).collect()


def _events_section(events: pl.DataFrame, selection: Selection) -> str:
    shown_events = events.head(EVENT_ROWS_AT_MOMENT)
    title = f"Slowest events that ran within {REACH_SECONDS} s of it, {selection}"
    if events.is_empty():
        return f"{title}: none"
    rows = [_event_cells(event) for event in shown_events.iter_rows(named=True)]
    table = format_table(EVENT_COLUMNS, rows, left_aligned={0, 2, 3, 4, 5})
    return "\n".join([f"{title}: {shown_of(shown_events, events)}", *table])


def _event_cells(event: dict) -> list[str]:
    """Return the cells of `EVENT_COLUMNS`."""
    return [
        clock_text(event["at"]),
        format_ms(event["ms"]),
        event["area"],
        event["name"],
        event["instance"] or "-",
        event["trace"] or "-",
    ]


def _is_timed_event() -> pl.Expr:
    """Tell the records of one event with a time; the others hold a sum, a size or a state."""
    return (pl.col("count") == 1) & pl.col("ms").is_not_null()


def _section(title: str, rows: Sequence[dict], columns: dict[str, Callable[[dict], str]], left_aligned: set[int]) -> str:
    if not rows:
        return f"{title}: none sampled"
    cells = [[cell(row) for cell in columns.values()] for row in rows]
    return "\n".join([f"{title}: {len(rows)}", *format_table(list(columns), cells, left_aligned)])


def _by_cpu(groups: Sequence[dict]) -> list[dict]:
    return sorted(groups, key=lambda group: group.get("cpu_ms", 0), reverse=True)


def _figure(figures: dict, key: str, format_value: Callable[[float], str]) -> str:
    return format_value(figures[key]) if key in figures else "-"


def _cores_text(group: dict, machine_detail: dict) -> str:
    """Tell the CPU time of a group as the number of cores it kept busy during the machine's interval."""
    if "cpu_ms" not in group or not machine_detail.get("interval_ms"):
        return "-"
    return f"{group['cpu_ms'] / machine_detail['interval_ms']:.1f} cores"


def _busy_share_text(detail: dict) -> str:
    if "cpu_busy_ms" not in detail or not detail.get("interval_ms") or not detail.get("cores"):
        return "-"
    return _format_share(detail["cpu_busy_ms"] / (detail["interval_ms"] * detail["cores"]))


def _format_share(share: float) -> str:
    return f"{share:.0%}"
