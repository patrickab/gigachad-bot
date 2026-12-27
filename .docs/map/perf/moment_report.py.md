# `perf/moment_report.py`

Answer what the machine was doing at a time: `--at`, `--slowest` and the machine's line of `--trace` of `perf.report`.

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/report.py`](report.py.md)
- [`perf/store.py`](store.py.md)

## Imported by

- [`perf/report.py`](report.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`machine_line`](#interface-machine_line) | function | ×1 | ×1 | Tell the machine's state at a moment in one line; `occasion` says what the moment is. | `perf/moment_report.py:105-111` |
| [`moment_report`](#interface-moment_report) | function | ×1 | ×1 | Show the machine, its processes, agents and event loops at a moment, and the slowest events around it. | `perf/moment_report.py:60-79` |
| [`slowest_report`](#interface-slowest_report) | function | ×1 | ×1 | List the slowest single events from `start` to `end`, both included, each with the machine's state at its end. | `perf/moment_report.py:82-102` |
| [`BUSIEST_KINDS_NAMED`](#interface-BUSIEST_KINDS_NAMED) | constant | ×0 | ×0 |  | `perf/moment_report.py:38` |
| [`ENDED_COMMANDS_NOTE`](#interface-ENDED_COMMANDS_NOTE) | constant | ×0 | ×0 |  | `perf/moment_report.py:54-57` |
| [`EVENT_COLUMNS`](#interface-EVENT_COLUMNS) | constant | ×0 | ×0 |  | `perf/moment_report.py:53` |
| [`EVENT_ROWS_AT_MOMENT`](#interface-EVENT_ROWS_AT_MOMENT) | constant | ×0 | ×0 |  | `perf/moment_report.py:37` |
| [`REACH_SECONDS`](#interface-REACH_SECONDS) | constant | ×0 | ×0 |  | `perf/moment_report.py:39` |
| [`SLOWEST_ROWS`](#interface-SLOWEST_ROWS) | constant | ×0 | ×0 |  | `perf/moment_report.py:36` |
| [`STALLED_SHARES`](#interface-STALLED_SHARES) | constant | ×0 | ×0 |  | `perf/moment_report.py:48-52` |
| [`STATES_FOR_READERS`](#interface-STATES_FOR_READERS) | constant | ×0 | ×0 |  | `perf/moment_report.py:41-47` |

<a id="interface-machine_line"></a>

**`machine_line`** · `perf/moment_report.py:105-111` · function · ×1 files · ×1 uses

```python
def machine_line(occasion: str, moment: datetime) -> str
```

Tell the machine's state at a moment in one line; `occasion` says what the moment is.

<a id="interface-moment_report"></a>

**`moment_report`** · `perf/moment_report.py:60-79` · function · ×1 files · ×1 uses

```python
def moment_report(moment: datetime, selection: Selection) -> str
```

Show the machine, its processes, agents and event loops at a moment, and the slowest events around it.

<a id="interface-slowest_report"></a>

**`slowest_report`** · `perf/moment_report.py:82-102` · function · ×1 files · ×1 uses

```python
def slowest_report(start: date, end: date, selection: Selection) -> str
```

List the slowest single events from `start` to `end`, both included, each with the machine's state at its end.

<a id="interface-BUSIEST_KINDS_NAMED"></a>

**`BUSIEST_KINDS_NAMED`** · `perf/moment_report.py:38` · constant · ×0 files · ×0 uses

```python
BUSIEST_KINDS_NAMED
```

<a id="interface-ENDED_COMMANDS_NOTE"></a>

**`ENDED_COMMANDS_NOTE`** · `perf/moment_report.py:54-57` · constant · ×0 files · ×0 uses

```python
ENDED_COMMANDS_NOTE
```

<a id="interface-EVENT_COLUMNS"></a>

**`EVENT_COLUMNS`** · `perf/moment_report.py:53` · constant · ×0 files · ×0 uses

```python
EVENT_COLUMNS
```

<a id="interface-EVENT_ROWS_AT_MOMENT"></a>

**`EVENT_ROWS_AT_MOMENT`** · `perf/moment_report.py:37` · constant · ×0 files · ×0 uses

```python
EVENT_ROWS_AT_MOMENT
```

<a id="interface-REACH_SECONDS"></a>

**`REACH_SECONDS`** · `perf/moment_report.py:39` · constant · ×0 files · ×0 uses

```python
REACH_SECONDS
```

<a id="interface-SLOWEST_ROWS"></a>

**`SLOWEST_ROWS`** · `perf/moment_report.py:36` · constant · ×0 files · ×0 uses

```python
SLOWEST_ROWS
```

<a id="interface-STALLED_SHARES"></a>

**`STALLED_SHARES`** · `perf/moment_report.py:48-52` · constant · ×0 files · ×0 uses

```python
STALLED_SHARES
```

<a id="interface-STATES_FOR_READERS"></a>

**`STATES_FOR_READERS`** · `perf/moment_report.py:41-47` · constant · ×0 files · ×0 uses

```python
STATES_FOR_READERS
```
