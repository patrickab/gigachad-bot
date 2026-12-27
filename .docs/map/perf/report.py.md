# `perf/report.py`

Answer where the app's time goes: `uv run python -m perf.report`, the worst bottlenecks in about 40 lines.

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/browser_report.py`](browser_report.py.md)
- [`perf/moment_report.py`](moment_report.py.md)
- [`perf/recorder.py`](recorder.py.md)
- [`perf/store.py`](store.py.md)

## Imported by

- [`perf/bench/page.py`](bench/page.py.md)
- [`perf/browser_report.py`](browser_report.py.md)
- [`perf/follow.py`](follow.py.md)
- [`perf/moment_report.py`](moment_report.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Selection`](#interface-Selection) | class | ×3 | ×6 | Which records are asked for; None: all, for `instance` all but `INSTANCES_LEFT_OUT` unless `is_every_instance`. | `perf/report.py:60-95` |
| [`format_bytes`](#interface-format_bytes) | function | ×3 | ×12 |  | `perf/report.py:319-326` |
| [`format_count`](#interface-format_count) | function | ×3 | ×9 |  | `perf/report.py:329-330` |
| [`format_ms`](#interface-format_ms) | function | ×3 | ×17 |  | `perf/report.py:307-316` |
| [`format_table`](#interface-format_table) | function | ×3 | ×5 | Align cells into lines, the column names first. | `perf/report.py:339-347` |
| [`no_records_text`](#interface-no_records_text) | function | ×3 | ×4 |  | `perf/report.py:290-291` |
| [`INTERACTION_AREA`](#interface-INTERACTION_AREA) | constant | ×2 | ×3 |  | `perf/report.py:38` |
| [`broken_lines_line`](#interface-broken_lines_line) | function | ×2 | ×2 |  | `perf/report.py:440-441` |
| [`format_change`](#interface-format_change) | function | ×2 | ×2 |  | `perf/report.py:333-336` |
| [`range_text`](#interface-range_text) | function | ×2 | ×2 | Name the UTC days from `start` to `end`, both included, and when they begin and end for the reader. | `perf/report.py:294-299` |
| [`shown_of`](#interface-shown_of) | function | ×2 | ×6 |  | `perf/report.py:540-541` |
| [`Baseline`](#interface-Baseline) | class | ×1 | ×1 | The earlier records the figures are compared with; sums compare only between periods of equal length. | `perf/report.py:99-104` |
| [`MACHINE_SAMPLE_AREA`](#interface-MACHINE_SAMPLE_AREA) | constant | ×1 | ×2 |  | `perf/report.py:40` |
| [`MIN_EVENTS_FOR_PERCENTILES`](#interface-MIN_EVENTS_FOR_PERCENTILES) | constant | ×1 | ×1 |  | `perf/report.py:53` |
| [`SAMPLE_AREA`](#interface-SAMPLE_AREA) | constant | ×1 | ×1 |  | `perf/report.py:39` |
| [`SAMPLE_REACH`](#interface-SAMPLE_REACH) | constant | ×1 | ×6 |  | `perf/report.py:51` |
| [`SAMPLE_SCHEMA`](#interface-SAMPLE_SCHEMA) | constant | ×1 | ×1 |  | `perf/report.py:56` |
| [`add_range_arguments`](#interface-add_range_arguments) | function | ×1 | ×1 |  | `perf/report.py:350-353` |
| [`baseline_line`](#interface-baseline_line) | function | ×1 | ×1 |  | `perf/report.py:421-427` |
| [`clock_text`](#interface-clock_text) | function | ×1 | ×5 | Format a time for the reader; CET or CEST tells apart the hour that comes twice in autumn. | `perf/report.py:302-304` |
| [`compare`](#interface-compare) | function | ×1 | ×1 | Add to each group its earlier figures as `earlier_&lt;figure>`, null for a group that is new. | `perf/report.py:263-266` |
| [`complete_range`](#interface-complete_range) | function | ×1 | ×1 | Fill in the days that were not given, and refuse a range that ends before it starts. | `perf/report.py:356-361` |
| [`instance_text`](#interface-instance_text) | function | ×1 | ×1 |  | `perf/report.py:286-287` |
| [`is_of_instance`](#interface-is_of_instance) | function | ×1 | ×1 | Tell the records of an instance; None: of all but previews and agents' browsers. | `perf/report.py:279-283` |
| [`measure_groups`](#interface-measure_groups) | function | ×1 | ×2 | Reduce records to one row per area and name: sums, percentiles, and p95 without the events under load. | `perf/report.py:239-260` |
| [`rank_by_p95`](#interface-rank_by_p95) | function | ×1 | ×3 | Sort by p95, groups of too few events last: their p95 is just their slowest event. | `perf/report.py:273-276` |
| [`select_records`](#interface-select_records) | function | ×1 | ×2 | Return the asked records from `start` to `end` and the earlier ones, or those of a commit, to compare them with. | `perf/report.py:154-159` |
| [`COMMIT_LOOKBACK_DAYS`](#interface-COMMIT_LOOKBACK_DAYS) | constant | ×0 | ×0 |  | `perf/report.py:34` |
| [`DEFAULT_DAYS`](#interface-DEFAULT_DAYS) | constant | ×0 | ×0 |  | `perf/report.py:32` |
| [`GROUP_KEYS`](#interface-GROUP_KEYS) | constant | ×0 | ×0 |  | `perf/report.py:55` |
| [`INSTANCES`](#interface-INSTANCES) | constant | ×0 | ×0 |  | `perf/report.py:42` |
| [`INSTANCES_LEFT_OUT`](#interface-INSTANCES_LEFT_OUT) | constant | ×0 | ×0 |  | `perf/report.py:43` |
| [`LOADED_STALLED_SHARE`](#interface-LOADED_STALLED_SHARE) | constant | ×0 | ×0 |  | `perf/report.py:49` |
| [`MAIN_TABLE_ROWS`](#interface-MAIN_TABLE_ROWS) | constant | ×0 | ×0 |  | `perf/report.py:45` |
| [`READER_ZONE`](#interface-READER_ZONE) | constant | ×0 | ×0 |  | `perf/report.py:36` |
| [`SIDE_TABLE_ROWS`](#interface-SIDE_TABLE_ROWS) | constant | ×0 | ×0 |  | `perf/report.py:46` |
| [`SLOW_UNDER_LOAD_FACTOR`](#interface-SLOW_UNDER_LOAD_FACTOR) | constant | ×0 | ×0 |  | `perf/report.py:52` |
| [`TRACE_ROWS`](#interface-TRACE_ROWS) | constant | ×0 | ×0 |  | `perf/report.py:47` |
| [`bottleneck_report`](#interface-bottleneck_report) | function | ×0 | ×0 | Rank what took the most time from `start` to `end`, both included, and compare it with earlier records. | `perf/report.py:129-151` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/report.py:107-126` |
| [`rank_by_total`](#interface-rank_by_total) | function | ×0 | ×0 |  | `perf/report.py:269-270` |
| [`read_machine_samples`](#interface-read_machine_samples) | function | ×0 | ×0 | Read when this machine was loaded: `at`, `is_loaded`, oldest first; empty where no sampler ran. | `perf/report.py:202-212` |
| [`reader_time`](#interface-reader_time) | function | ×0 | ×0 | Read a clock time of Europe/Berlin, in the hour that comes twice in autumn its first; the seconds may be missing. | `perf/report.py:392-400` |
| [`trace_report`](#interface-trace_report) | function | ×0 | ×0 | Show the records of one action in the order they started, whichever process wrote them. | `perf/report.py:162-199` |

<a id="interface-Selection"></a>

**`Selection`** · `perf/report.py:60-95` · class · ×3 files · ×6 uses

```python
class Selection
```

Which records are asked for; None: all, for `instance` all but `INSTANCES_LEFT_OUT` unless `is_every_instance`.

<a id="interface-format_bytes"></a>

**`format_bytes`** · `perf/report.py:319-326` · function · ×3 files · ×12 uses

```python
def format_bytes(size: float | None) -> str
```

<a id="interface-format_count"></a>

**`format_count`** · `perf/report.py:329-330` · function · ×3 files · ×9 uses

```python
def format_count(count: float | None) -> str
```

<a id="interface-format_ms"></a>

**`format_ms`** · `perf/report.py:307-316` · function · ×3 files · ×17 uses

```python
def format_ms(ms: float | None) -> str
```

<a id="interface-format_table"></a>

**`format_table`** · `perf/report.py:339-347` · function · ×3 files · ×5 uses

```python
def format_table(columns: Sequence[str], rows: Sequence[Sequence[str]], left_aligned: set[int]) -> list[str]
```

Align cells into lines, the column names first.

<a id="interface-no_records_text"></a>

**`no_records_text`** · `perf/report.py:290-291` · function · ×3 files · ×4 uses

```python
def no_records_text(start: date, end: date, subject: str) -> str
```

<a id="interface-INTERACTION_AREA"></a>

**`INTERACTION_AREA`** · `perf/report.py:38` · constant · ×2 files · ×3 uses

```python
INTERACTION_AREA
```

<a id="interface-broken_lines_line"></a>

**`broken_lines_line`** · `perf/report.py:440-441` · function · ×2 files · ×2 uses

```python
def broken_lines_line(start: date, end: date) -> str
```

<a id="interface-format_change"></a>

**`format_change`** · `perf/report.py:333-336` · function · ×2 files · ×2 uses

```python
def format_change(new: float | None, old: float | None) -> str
```

<a id="interface-range_text"></a>

**`range_text`** · `perf/report.py:294-299` · function · ×2 files · ×2 uses

```python
def range_text(start: date, end: date) -> str
```

Name the UTC days from `start` to `end`, both included, and when they begin and end for the reader.

<a id="interface-shown_of"></a>

**`shown_of`** · `perf/report.py:540-541` · function · ×2 files · ×6 uses

```python
def shown_of(shown: pl.DataFrame, found: pl.DataFrame) -> str
```

<a id="interface-Baseline"></a>

**`Baseline`** · `perf/report.py:99-104` · class · ×1 files · ×1 uses

```python
class Baseline
```

The earlier records the figures are compared with; sums compare only between periods of equal length.

<a id="interface-MACHINE_SAMPLE_AREA"></a>

**`MACHINE_SAMPLE_AREA`** · `perf/report.py:40` · constant · ×1 files · ×2 uses

```python
MACHINE_SAMPLE_AREA
```

<a id="interface-MIN_EVENTS_FOR_PERCENTILES"></a>

**`MIN_EVENTS_FOR_PERCENTILES`** · `perf/report.py:53` · constant · ×1 files · ×1 uses

```python
MIN_EVENTS_FOR_PERCENTILES
```

<a id="interface-SAMPLE_AREA"></a>

**`SAMPLE_AREA`** · `perf/report.py:39` · constant · ×1 files · ×1 uses

```python
SAMPLE_AREA
```

<a id="interface-SAMPLE_REACH"></a>

**`SAMPLE_REACH`** · `perf/report.py:51` · constant · ×1 files · ×6 uses

```python
SAMPLE_REACH
```

<a id="interface-SAMPLE_SCHEMA"></a>

**`SAMPLE_SCHEMA`** · `perf/report.py:56` · constant · ×1 files · ×1 uses

```python
SAMPLE_SCHEMA
```

<a id="interface-add_range_arguments"></a>

**`add_range_arguments`** · `perf/report.py:350-353` · function · ×1 files · ×1 uses

```python
def add_range_arguments(parser: argparse.ArgumentParser, default_days: int) -> None
```

<a id="interface-baseline_line"></a>

**`baseline_line`** · `perf/report.py:421-427` · function · ×1 files · ×1 uses

```python
def baseline_line(baseline: Baseline, selection: Selection) -> str
```

<a id="interface-clock_text"></a>

**`clock_text`** · `perf/report.py:302-304` · function · ×1 files · ×5 uses

```python
def clock_text(at: datetime) -> str
```

Format a time for the reader; CET or CEST tells apart the hour that comes twice in autumn.

<a id="interface-compare"></a>

**`compare`** · `perf/report.py:263-266` · function · ×1 files · ×1 uses

```python
def compare(figures: pl.DataFrame, earlier_figures: pl.DataFrame) -> pl.DataFrame
```

Add to each group its earlier figures as `earlier_<figure>`, null for a group that is new.

<a id="interface-complete_range"></a>

**`complete_range`** · `perf/report.py:356-361` · function · ×1 files · ×1 uses

```python
def complete_range(parser: argparse.ArgumentParser, options: argparse.Namespace, default_days: int) -> None
```

Fill in the days that were not given, and refuse a range that ends before it starts.

<a id="interface-instance_text"></a>

**`instance_text`** · `perf/report.py:286-287` · function · ×1 files · ×1 uses

```python
def instance_text(instance: str | None) -> str
```

<a id="interface-is_of_instance"></a>

**`is_of_instance`** · `perf/report.py:279-283` · function · ×1 files · ×1 uses

```python
def is_of_instance(instance: str | None) -> pl.Expr
```

Tell the records of an instance; None: of all but previews and agents' browsers.

<a id="interface-measure_groups"></a>

**`measure_groups`** · `perf/report.py:239-260` · function · ×1 files · ×2 uses

```python
def measure_groups(records: pl.LazyFrame, samples: pl.DataFrame) -> pl.DataFrame
```

Reduce records to one row per area and name: sums, percentiles, and p95 without the events under load.

A long event counts as under load when the machine was loaded at its end; one without a sample does not.

<a id="interface-rank_by_p95"></a>

**`rank_by_p95`** · `perf/report.py:273-276` · function · ×1 files · ×3 uses

```python
def rank_by_p95(figures: pl.DataFrame) -> pl.DataFrame
```

Sort by p95, groups of too few events last: their p95 is just their slowest event.

<a id="interface-select_records"></a>

**`select_records`** · `perf/report.py:154-159` · function · ×1 files · ×2 uses

```python
def select_records(start: date, end: date, selection: Selection, against_commit: str | None = None) -> tuple[pl.LazyFrame, Baseline]
```

Return the asked records from `start` to `end` and the earlier ones, or those of a commit, to compare them with.

<a id="interface-COMMIT_LOOKBACK_DAYS"></a>

**`COMMIT_LOOKBACK_DAYS`** · `perf/report.py:34` · constant · ×0 files · ×0 uses

```python
COMMIT_LOOKBACK_DAYS
```

<a id="interface-DEFAULT_DAYS"></a>

**`DEFAULT_DAYS`** · `perf/report.py:32` · constant · ×0 files · ×0 uses

```python
DEFAULT_DAYS
```

<a id="interface-GROUP_KEYS"></a>

**`GROUP_KEYS`** · `perf/report.py:55` · constant · ×0 files · ×0 uses

```python
GROUP_KEYS
```

<a id="interface-INSTANCES"></a>

**`INSTANCES`** · `perf/report.py:42` · constant · ×0 files · ×0 uses

```python
INSTANCES
```

<a id="interface-INSTANCES_LEFT_OUT"></a>

**`INSTANCES_LEFT_OUT`** · `perf/report.py:43` · constant · ×0 files · ×0 uses

```python
INSTANCES_LEFT_OUT
```

<a id="interface-LOADED_STALLED_SHARE"></a>

**`LOADED_STALLED_SHARE`** · `perf/report.py:49` · constant · ×0 files · ×0 uses

```python
LOADED_STALLED_SHARE
```

<a id="interface-MAIN_TABLE_ROWS"></a>

**`MAIN_TABLE_ROWS`** · `perf/report.py:45` · constant · ×0 files · ×0 uses

```python
MAIN_TABLE_ROWS
```

<a id="interface-READER_ZONE"></a>

**`READER_ZONE`** · `perf/report.py:36` · constant · ×0 files · ×0 uses

```python
READER_ZONE
```

<a id="interface-SIDE_TABLE_ROWS"></a>

**`SIDE_TABLE_ROWS`** · `perf/report.py:46` · constant · ×0 files · ×0 uses

```python
SIDE_TABLE_ROWS
```

<a id="interface-SLOW_UNDER_LOAD_FACTOR"></a>

**`SLOW_UNDER_LOAD_FACTOR`** · `perf/report.py:52` · constant · ×0 files · ×0 uses

```python
SLOW_UNDER_LOAD_FACTOR
```

<a id="interface-TRACE_ROWS"></a>

**`TRACE_ROWS`** · `perf/report.py:47` · constant · ×0 files · ×0 uses

```python
TRACE_ROWS
```

<a id="interface-bottleneck_report"></a>

**`bottleneck_report`** · `perf/report.py:129-151` · function · ×0 files · ×0 uses

```python
def bottleneck_report(start: date, end: date, selection: Selection, against_commit: str | None = None) -> str
```

Rank what took the most time from `start` to `end`, both included, and compare it with earlier records.

<a id="interface-main"></a>

**`main`** · `perf/report.py:107-126` · function · ×0 files · ×0 uses

```python
def main(arguments: Sequence[str] | None = None) -> None
```

<a id="interface-rank_by_total"></a>

**`rank_by_total`** · `perf/report.py:269-270` · function · ×0 files · ×0 uses

```python
def rank_by_total(figures: pl.DataFrame) -> pl.DataFrame
```

<a id="interface-read_machine_samples"></a>

**`read_machine_samples`** · `perf/report.py:202-212` · function · ×0 files · ×0 uses

```python
def read_machine_samples(start: date, end: date) -> pl.DataFrame
```

Read when this machine was loaded: `at`, `is_loaded`, oldest first; empty where no sampler ran.

Reaches `SAMPLE_REACH` into the day after `end`: there lies the sample of the last events.

<a id="interface-reader_time"></a>

**`reader_time`** · `perf/report.py:392-400` · function · ×0 files · ×0 uses

```python
def reader_time(text: str) -> datetime
```

Read a clock time of Europe/Berlin, in the hour that comes twice in autumn its first; the seconds may be missing.

<a id="interface-trace_report"></a>

**`trace_report`** · `perf/report.py:162-199` · function · ×0 files · ×0 uses

```python
def trace_report(start: date, end: date, selection: Selection, trace: str) -> str
```

Show the records of one action in the order they started, whichever process wrote them.
