# `perf/report.py`

Answer where the app's time goes: `uv run python -m perf.report`, the worst bottlenecks in about 40 lines.

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/browser_report.py`](browser_report.py.md)
- [`perf/recorder.py`](recorder.py.md)
- [`perf/store.py`](store.py.md)

## Imported by

- [`perf/bench/page.py`](bench/page.py.md)
- [`perf/browser_report.py`](browser_report.py.md)
- [`perf/follow.py`](follow.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`INTERACTION_AREA`](#interface-INTERACTION_AREA) | constant | ×2 | ×3 |  | `perf/report.py:32` |
| [`Selection`](#interface-Selection) | class | ×2 | ×2 | Which records are asked for; None: all, for `instance` all but `INSTANCES_LEFT_OUT` unless `is_every_instance`. | `perf/report.py:52-76` |
| [`format_bytes`](#interface-format_bytes) | function | ×2 | ×6 |  | `perf/report.py:254-261` |
| [`format_change`](#interface-format_change) | function | ×2 | ×2 |  | `perf/report.py:268-271` |
| [`format_count`](#interface-format_count) | function | ×2 | ×8 |  | `perf/report.py:264-265` |
| [`format_ms`](#interface-format_ms) | function | ×2 | ×13 |  | `perf/report.py:242-251` |
| [`format_table`](#interface-format_table) | function | ×2 | ×2 | Align cells into lines, the column names first. | `perf/report.py:274-282` |
| [`no_records_text`](#interface-no_records_text) | function | ×2 | ×2 |  | `perf/report.py:238-239` |
| [`Baseline`](#interface-Baseline) | class | ×1 | ×1 | The earlier records the figures are compared with; sums compare only between periods of equal length. | `perf/report.py:80-85` |
| [`MIN_EVENTS_FOR_PERCENTILES`](#interface-MIN_EVENTS_FOR_PERCENTILES) | constant | ×1 | ×1 |  | `perf/report.py:45` |
| [`SAMPLE_SCHEMA`](#interface-SAMPLE_SCHEMA) | constant | ×1 | ×1 |  | `perf/report.py:48` |
| [`add_range_arguments`](#interface-add_range_arguments) | function | ×1 | ×1 |  | `perf/report.py:285-289` |
| [`baseline_line`](#interface-baseline_line) | function | ×1 | ×1 |  | `perf/report.py:333-339` |
| [`broken_lines_line`](#interface-broken_lines_line) | function | ×1 | ×1 |  | `perf/report.py:352-353` |
| [`compare`](#interface-compare) | function | ×1 | ×1 | Add to each group its earlier figures as `earlier_&lt;figure>`, null for a group that is new. | `perf/report.py:211-214` |
| [`complete_range`](#interface-complete_range) | function | ×1 | ×1 | Fill in the first day where none was given, and refuse a range that ends before it starts. | `perf/report.py:292-296` |
| [`instance_text`](#interface-instance_text) | function | ×1 | ×1 |  | `perf/report.py:234-235` |
| [`is_of_instance`](#interface-is_of_instance) | function | ×1 | ×1 | Tell the records of an instance; None: of all but previews and agents' browsers. | `perf/report.py:227-231` |
| [`measure_groups`](#interface-measure_groups) | function | ×1 | ×2 | Reduce records to one row per area and name: sums, percentiles, and p95 without the events under load. | `perf/report.py:187-208` |
| [`rank_by_p95`](#interface-rank_by_p95) | function | ×1 | ×3 | Sort by p95, groups of too few events last: their p95 is just their slowest event. | `perf/report.py:221-224` |
| [`select_records`](#interface-select_records) | function | ×1 | ×2 | Return the asked records from `start` to `end` and the earlier ones, or those of a commit, to compare them with. | `perf/report.py:126-131` |
| [`shown_of`](#interface-shown_of) | function | ×1 | ×4 |  | `perf/report.py:451-452` |
| [`COMMIT_LOOKBACK_DAYS`](#interface-COMMIT_LOOKBACK_DAYS) | constant | ×0 | ×0 |  | `perf/report.py:30` |
| [`DEFAULT_DAYS`](#interface-DEFAULT_DAYS) | constant | ×0 | ×0 |  | `perf/report.py:28` |
| [`GROUP_KEYS`](#interface-GROUP_KEYS) | constant | ×0 | ×0 |  | `perf/report.py:47` |
| [`INSTANCES`](#interface-INSTANCES) | constant | ×0 | ×0 |  | `perf/report.py:34` |
| [`INSTANCES_LEFT_OUT`](#interface-INSTANCES_LEFT_OUT) | constant | ×0 | ×0 |  | `perf/report.py:35` |
| [`LOADED_STALLED_SHARE`](#interface-LOADED_STALLED_SHARE) | constant | ×0 | ×0 |  | `perf/report.py:41` |
| [`MAIN_TABLE_ROWS`](#interface-MAIN_TABLE_ROWS) | constant | ×0 | ×0 |  | `perf/report.py:37` |
| [`SAMPLE_REACH`](#interface-SAMPLE_REACH) | constant | ×0 | ×0 |  | `perf/report.py:43` |
| [`SIDE_TABLE_ROWS`](#interface-SIDE_TABLE_ROWS) | constant | ×0 | ×0 |  | `perf/report.py:38` |
| [`SLOW_UNDER_LOAD_FACTOR`](#interface-SLOW_UNDER_LOAD_FACTOR) | constant | ×0 | ×0 |  | `perf/report.py:44` |
| [`TRACE_ROWS`](#interface-TRACE_ROWS) | constant | ×0 | ×0 |  | `perf/report.py:39` |
| [`bottleneck_report`](#interface-bottleneck_report) | function | ×0 | ×0 | Rank what took the most time from `start` to `end`, both included, and compare it with earlier records. | `perf/report.py:101-123` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/report.py:88-98` |
| [`rank_by_total`](#interface-rank_by_total) | function | ×0 | ×0 |  | `perf/report.py:217-218` |
| [`read_machine_samples`](#interface-read_machine_samples) | function | ×0 | ×0 | Read when this machine was loaded: `at`, `is_loaded`, oldest first; empty where the sampler did not run. | `perf/report.py:171-184` |
| [`trace_report`](#interface-trace_report) | function | ×0 | ×0 | Show the records of one action in the order they started, whichever process wrote them. | `perf/report.py:134-168` |

<a id="interface-INTERACTION_AREA"></a>

**`INTERACTION_AREA`** · `perf/report.py:32` · constant · ×2 files · ×3 uses

```python
INTERACTION_AREA
```

<a id="interface-Selection"></a>

**`Selection`** · `perf/report.py:52-76` · class · ×2 files · ×2 uses

```python
class Selection
```

Which records are asked for; None: all, for `instance` all but `INSTANCES_LEFT_OUT` unless `is_every_instance`.

<a id="interface-format_bytes"></a>

**`format_bytes`** · `perf/report.py:254-261` · function · ×2 files · ×6 uses

```python
def format_bytes(size: float | None) -> str
```

<a id="interface-format_change"></a>

**`format_change`** · `perf/report.py:268-271` · function · ×2 files · ×2 uses

```python
def format_change(new: float | None, old: float | None) -> str
```

<a id="interface-format_count"></a>

**`format_count`** · `perf/report.py:264-265` · function · ×2 files · ×8 uses

```python
def format_count(count: float | None) -> str
```

<a id="interface-format_ms"></a>

**`format_ms`** · `perf/report.py:242-251` · function · ×2 files · ×13 uses

```python
def format_ms(ms: float | None) -> str
```

<a id="interface-format_table"></a>

**`format_table`** · `perf/report.py:274-282` · function · ×2 files · ×2 uses

```python
def format_table(columns: Sequence[str], rows: Sequence[Sequence[str]], left_aligned: set[int]) -> list[str]
```

Align cells into lines, the column names first.

<a id="interface-no_records_text"></a>

**`no_records_text`** · `perf/report.py:238-239` · function · ×2 files · ×2 uses

```python
def no_records_text(start: date, end: date, subject: str) -> str
```

<a id="interface-Baseline"></a>

**`Baseline`** · `perf/report.py:80-85` · class · ×1 files · ×1 uses

```python
class Baseline
```

The earlier records the figures are compared with; sums compare only between periods of equal length.

<a id="interface-MIN_EVENTS_FOR_PERCENTILES"></a>

**`MIN_EVENTS_FOR_PERCENTILES`** · `perf/report.py:45` · constant · ×1 files · ×1 uses

```python
MIN_EVENTS_FOR_PERCENTILES
```

<a id="interface-SAMPLE_SCHEMA"></a>

**`SAMPLE_SCHEMA`** · `perf/report.py:48` · constant · ×1 files · ×1 uses

```python
SAMPLE_SCHEMA
```

<a id="interface-add_range_arguments"></a>

**`add_range_arguments`** · `perf/report.py:285-289` · function · ×1 files · ×1 uses

```python
def add_range_arguments(parser: argparse.ArgumentParser, default_days: int) -> None
```

<a id="interface-baseline_line"></a>

**`baseline_line`** · `perf/report.py:333-339` · function · ×1 files · ×1 uses

```python
def baseline_line(baseline: Baseline) -> str
```

<a id="interface-broken_lines_line"></a>

**`broken_lines_line`** · `perf/report.py:352-353` · function · ×1 files · ×1 uses

```python
def broken_lines_line(start: date, end: date) -> str
```

<a id="interface-compare"></a>

**`compare`** · `perf/report.py:211-214` · function · ×1 files · ×1 uses

```python
def compare(figures: pl.DataFrame, earlier_figures: pl.DataFrame) -> pl.DataFrame
```

Add to each group its earlier figures as `earlier_<figure>`, null for a group that is new.

<a id="interface-complete_range"></a>

**`complete_range`** · `perf/report.py:292-296` · function · ×1 files · ×1 uses

```python
def complete_range(parser: argparse.ArgumentParser, options: argparse.Namespace, default_days: int) -> None
```

Fill in the first day where none was given, and refuse a range that ends before it starts.

<a id="interface-instance_text"></a>

**`instance_text`** · `perf/report.py:234-235` · function · ×1 files · ×1 uses

```python
def instance_text(instance: str | None) -> str
```

<a id="interface-is_of_instance"></a>

**`is_of_instance`** · `perf/report.py:227-231` · function · ×1 files · ×1 uses

```python
def is_of_instance(instance: str | None) -> pl.Expr
```

Tell the records of an instance; None: of all but previews and agents' browsers.

<a id="interface-measure_groups"></a>

**`measure_groups`** · `perf/report.py:187-208` · function · ×1 files · ×2 uses

```python
def measure_groups(records: pl.LazyFrame, samples: pl.DataFrame) -> pl.DataFrame
```

Reduce records to one row per area and name: sums, percentiles, and p95 without the events under load.

A long event counts as under load when the machine was loaded at its end; one without a sample does not.

<a id="interface-rank_by_p95"></a>

**`rank_by_p95`** · `perf/report.py:221-224` · function · ×1 files · ×3 uses

```python
def rank_by_p95(figures: pl.DataFrame) -> pl.DataFrame
```

Sort by p95, groups of too few events last: their p95 is just their slowest event.

<a id="interface-select_records"></a>

**`select_records`** · `perf/report.py:126-131` · function · ×1 files · ×2 uses

```python
def select_records(start: date, end: date, selection: Selection, against_commit: str | None = None) -> tuple[pl.LazyFrame, Baseline]
```

Return the asked records from `start` to `end` and the earlier ones, or those of a commit, to compare them with.

<a id="interface-shown_of"></a>

**`shown_of`** · `perf/report.py:451-452` · function · ×1 files · ×4 uses

```python
def shown_of(shown: pl.DataFrame, found: pl.DataFrame) -> str
```

<a id="interface-COMMIT_LOOKBACK_DAYS"></a>

**`COMMIT_LOOKBACK_DAYS`** · `perf/report.py:30` · constant · ×0 files · ×0 uses

```python
COMMIT_LOOKBACK_DAYS
```

<a id="interface-DEFAULT_DAYS"></a>

**`DEFAULT_DAYS`** · `perf/report.py:28` · constant · ×0 files · ×0 uses

```python
DEFAULT_DAYS
```

<a id="interface-GROUP_KEYS"></a>

**`GROUP_KEYS`** · `perf/report.py:47` · constant · ×0 files · ×0 uses

```python
GROUP_KEYS
```

<a id="interface-INSTANCES"></a>

**`INSTANCES`** · `perf/report.py:34` · constant · ×0 files · ×0 uses

```python
INSTANCES
```

<a id="interface-INSTANCES_LEFT_OUT"></a>

**`INSTANCES_LEFT_OUT`** · `perf/report.py:35` · constant · ×0 files · ×0 uses

```python
INSTANCES_LEFT_OUT
```

<a id="interface-LOADED_STALLED_SHARE"></a>

**`LOADED_STALLED_SHARE`** · `perf/report.py:41` · constant · ×0 files · ×0 uses

```python
LOADED_STALLED_SHARE
```

<a id="interface-MAIN_TABLE_ROWS"></a>

**`MAIN_TABLE_ROWS`** · `perf/report.py:37` · constant · ×0 files · ×0 uses

```python
MAIN_TABLE_ROWS
```

<a id="interface-SAMPLE_REACH"></a>

**`SAMPLE_REACH`** · `perf/report.py:43` · constant · ×0 files · ×0 uses

```python
SAMPLE_REACH
```

<a id="interface-SIDE_TABLE_ROWS"></a>

**`SIDE_TABLE_ROWS`** · `perf/report.py:38` · constant · ×0 files · ×0 uses

```python
SIDE_TABLE_ROWS
```

<a id="interface-SLOW_UNDER_LOAD_FACTOR"></a>

**`SLOW_UNDER_LOAD_FACTOR`** · `perf/report.py:44` · constant · ×0 files · ×0 uses

```python
SLOW_UNDER_LOAD_FACTOR
```

<a id="interface-TRACE_ROWS"></a>

**`TRACE_ROWS`** · `perf/report.py:39` · constant · ×0 files · ×0 uses

```python
TRACE_ROWS
```

<a id="interface-bottleneck_report"></a>

**`bottleneck_report`** · `perf/report.py:101-123` · function · ×0 files · ×0 uses

```python
def bottleneck_report(start: date, end: date, selection: Selection, against_commit: str | None = None) -> str
```

Rank what took the most time from `start` to `end`, both included, and compare it with earlier records.

<a id="interface-main"></a>

**`main`** · `perf/report.py:88-98` · function · ×0 files · ×0 uses

```python
def main(arguments: Sequence[str] | None = None) -> None
```

<a id="interface-rank_by_total"></a>

**`rank_by_total`** · `perf/report.py:217-218` · function · ×0 files · ×0 uses

```python
def rank_by_total(figures: pl.DataFrame) -> pl.DataFrame
```

<a id="interface-read_machine_samples"></a>

**`read_machine_samples`** · `perf/report.py:171-184` · function · ×0 files · ×0 uses

```python
def read_machine_samples(start: date, end: date) -> pl.DataFrame
```

Read when this machine was loaded: `at`, `is_loaded`, oldest first; empty where the sampler did not run.

<a id="interface-trace_report"></a>

**`trace_report`** · `perf/report.py:134-168` · function · ×0 files · ×0 uses

```python
def trace_report(start: date, end: date, selection: Selection, trace: str) -> str
```

Show the records of one action in the order they started, whichever process wrote them.
