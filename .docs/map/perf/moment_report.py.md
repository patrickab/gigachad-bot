# `perf/moment_report.py`

Reports what the machine, its processes and agents were doing at a given time or during the slowest events.

It backs the `--at` and `--slowest` views of `perf.report`, so that a slow event can be told apart from a busy machine.

Consumes:
- The samples `sample.machine`, `sample.agents` and `sample.loop` and their `detail` figures
- Single timed records (count 1 with a time)

Provides:
- The report on one moment and the list of the slowest events
- A one-line machine state at a moment, which the trace view shows

Invariants:
- A figure a sample lacks is shown as `-`, never as 0

Facts:
- A sample describes the interval ending at its time, so the first sample within 15 s after a moment counts
- Events and samples are read into the next day's files too, since a record is written when it ends

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/report_parts.py`](report_parts.py.md)
- [`perf/store.py`](store.py.md)

## Imported by

- [`perf/report.py`](report.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`machine_line`](#interface-machine_line) | function | ×1 | ×1 | Tell the machine's state at a moment in one line; `occasion` says what the moment is. | `perf/moment_report.py:95-101` |
| [`moment_report`](#interface-moment_report) | function | ×1 | ×1 | Show the machine, its processes, agents and event loops at a moment, and the slowest events around it. | `perf/moment_report.py:50-69` |
| [`slowest_report`](#interface-slowest_report) | function | ×1 | ×1 | List the slowest single events from `start` to `end`, both included, each with the machine's state at its end. | `perf/moment_report.py:72-92` |
| [`BUSIEST_KINDS_NAMED`](#interface-BUSIEST_KINDS_NAMED) | constant | ×0 | ×0 |  | `perf/moment_report.py:28` |
| [`ENDED_COMMANDS_NOTE`](#interface-ENDED_COMMANDS_NOTE) | constant | ×0 | ×0 |  | `perf/moment_report.py:44-47` |
| [`EVENT_COLUMNS`](#interface-EVENT_COLUMNS) | constant | ×0 | ×0 |  | `perf/moment_report.py:43` |
| [`EVENT_ROWS_AT_MOMENT`](#interface-EVENT_ROWS_AT_MOMENT) | constant | ×0 | ×0 |  | `perf/moment_report.py:27` |
| [`REACH_SECONDS`](#interface-REACH_SECONDS) | constant | ×0 | ×0 |  | `perf/moment_report.py:29` |
| [`SLOWEST_ROWS`](#interface-SLOWEST_ROWS) | constant | ×0 | ×0 |  | `perf/moment_report.py:26` |
| [`STALLED_SHARES`](#interface-STALLED_SHARES) | constant | ×0 | ×0 |  | `perf/moment_report.py:38-42` |
| [`STATES_FOR_READERS`](#interface-STATES_FOR_READERS) | constant | ×0 | ×0 |  | `perf/moment_report.py:31-37` |

<a id="interface-machine_line"></a>

**`machine_line`** · `perf/moment_report.py:95-101` · function · ×1 files · ×1 uses

```python
def machine_line(occasion: str, moment: datetime) -> str
```

Tell the machine's state at a moment in one line; `occasion` says what the moment is.

<a id="interface-moment_report"></a>

**`moment_report`** · `perf/moment_report.py:50-69` · function · ×1 files · ×1 uses

```python
def moment_report(moment: datetime, selection: Selection) -> str
```

Show the machine, its processes, agents and event loops at a moment, and the slowest events around it.

<a id="interface-slowest_report"></a>

**`slowest_report`** · `perf/moment_report.py:72-92` · function · ×1 files · ×1 uses

```python
def slowest_report(start: date, end: date, selection: Selection) -> str
```

List the slowest single events from `start` to `end`, both included, each with the machine's state at its end.

<a id="interface-BUSIEST_KINDS_NAMED"></a>

**`BUSIEST_KINDS_NAMED`** · `perf/moment_report.py:28` · constant · ×0 files · ×0 uses

```python
BUSIEST_KINDS_NAMED
```

<a id="interface-ENDED_COMMANDS_NOTE"></a>

**`ENDED_COMMANDS_NOTE`** · `perf/moment_report.py:44-47` · constant · ×0 files · ×0 uses

```python
ENDED_COMMANDS_NOTE
```

<a id="interface-EVENT_COLUMNS"></a>

**`EVENT_COLUMNS`** · `perf/moment_report.py:43` · constant · ×0 files · ×0 uses

```python
EVENT_COLUMNS
```

<a id="interface-EVENT_ROWS_AT_MOMENT"></a>

**`EVENT_ROWS_AT_MOMENT`** · `perf/moment_report.py:27` · constant · ×0 files · ×0 uses

```python
EVENT_ROWS_AT_MOMENT
```

<a id="interface-REACH_SECONDS"></a>

**`REACH_SECONDS`** · `perf/moment_report.py:29` · constant · ×0 files · ×0 uses

```python
REACH_SECONDS
```

<a id="interface-SLOWEST_ROWS"></a>

**`SLOWEST_ROWS`** · `perf/moment_report.py:26` · constant · ×0 files · ×0 uses

```python
SLOWEST_ROWS
```

<a id="interface-STALLED_SHARES"></a>

**`STALLED_SHARES`** · `perf/moment_report.py:38-42` · constant · ×0 files · ×0 uses

```python
STALLED_SHARES
```

<a id="interface-STATES_FOR_READERS"></a>

**`STATES_FOR_READERS`** · `perf/moment_report.py:31-37` · constant · ×0 files · ×0 uses

```python
STATES_FOR_READERS
```
