# `perf/report.py`

Answer where the app's time goes: `uv run python -m perf.report` ranks what took the most time among the recorded…

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/browser_report.py`](browser_report.py.md)
- [`perf/moment_report.py`](moment_report.py.md)
- [`perf/report_parts.py`](report_parts.py.md)
- [`perf/store.py`](store.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEFAULT_DAYS`](#interface-DEFAULT_DAYS) | constant | ×0 | ×0 |  | `perf/report.py:47` |
| [`LOADED_STALLED_SHARE`](#interface-LOADED_STALLED_SHARE) | constant | ×0 | ×0 |  | `perf/report.py:53` |
| [`MAIN_TABLE_ROWS`](#interface-MAIN_TABLE_ROWS) | constant | ×0 | ×0 |  | `perf/report.py:49` |
| [`SIDE_TABLE_ROWS`](#interface-SIDE_TABLE_ROWS) | constant | ×0 | ×0 |  | `perf/report.py:50` |
| [`TRACE_ROWS`](#interface-TRACE_ROWS) | constant | ×0 | ×0 |  | `perf/report.py:51` |
| [`bottleneck_report`](#interface-bottleneck_report) | function | ×0 | ×0 | Rank what took the most time from `start` to `end`, both included, and compare it with earlier records. | `perf/report.py:72-94` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/report.py:56-69` |
| [`read_machine_samples`](#interface-read_machine_samples) | function | ×0 | ×0 | Read when this machine was loaded: `at`, `is_loaded`, oldest first; empty where no sampler ran. | `perf/report.py:135-143` |
| [`reader_time`](#interface-reader_time) | function | ×0 | ×0 | Read a clock time of Europe/Berlin, in the hour that comes twice in autumn its first; the seconds may be missing. | `perf/report.py:289-297` |
| [`trace_report`](#interface-trace_report) | function | ×0 | ×0 | Show the records of one action in the order they started, whichever process wrote them. | `perf/report.py:97-132` |

<a id="interface-DEFAULT_DAYS"></a>

**`DEFAULT_DAYS`** · `perf/report.py:47` · constant · ×0 files · ×0 uses

```python
DEFAULT_DAYS
```

<a id="interface-LOADED_STALLED_SHARE"></a>

**`LOADED_STALLED_SHARE`** · `perf/report.py:53` · constant · ×0 files · ×0 uses

```python
LOADED_STALLED_SHARE
```

<a id="interface-MAIN_TABLE_ROWS"></a>

**`MAIN_TABLE_ROWS`** · `perf/report.py:49` · constant · ×0 files · ×0 uses

```python
MAIN_TABLE_ROWS
```

<a id="interface-SIDE_TABLE_ROWS"></a>

**`SIDE_TABLE_ROWS`** · `perf/report.py:50` · constant · ×0 files · ×0 uses

```python
SIDE_TABLE_ROWS
```

<a id="interface-TRACE_ROWS"></a>

**`TRACE_ROWS`** · `perf/report.py:51` · constant · ×0 files · ×0 uses

```python
TRACE_ROWS
```

<a id="interface-bottleneck_report"></a>

**`bottleneck_report`** · `perf/report.py:72-94` · function · ×0 files · ×0 uses

```python
def bottleneck_report(start: date, end: date, selection: Selection, against_commit: str | None = None) -> str
```

Rank what took the most time from `start` to `end`, both included, and compare it with earlier records.

<a id="interface-main"></a>

**`main`** · `perf/report.py:56-69` · function · ×0 files · ×0 uses

```python
def main(arguments: Sequence[str] | None = None) -> None
```

<a id="interface-read_machine_samples"></a>

**`read_machine_samples`** · `perf/report.py:135-143` · function · ×0 files · ×0 uses

```python
def read_machine_samples(start: date, end: date) -> pl.DataFrame
```

Read when this machine was loaded: `at`, `is_loaded`, oldest first; empty where no sampler ran.

<a id="interface-reader_time"></a>

**`reader_time`** · `perf/report.py:289-297` · function · ×0 files · ×0 uses

```python
def reader_time(text: str) -> datetime
```

Read a clock time of Europe/Berlin, in the hour that comes twice in autumn its first; the seconds may be missing.

<a id="interface-trace_report"></a>

**`trace_report`** · `perf/report.py:97-132` · function · ×0 files · ×0 uses

```python
def trace_report(start: date, end: date, selection: Selection, trace: str) -> str
```

Show the records of one action in the order they started, whichever process wrote them.
