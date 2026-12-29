# `perf/report_parts.py`

Shared rules of the performance reports: which records count, what they are compared with and how they print.

Consumes:
- The record scans of the store

Provides:
- Record selection with its baseline: the equally long period before, or a commit's records
- Per area and name sums, percentiles and a mark for groups slow only under load
- Common range arguments, tables and number formats

Invariants:
- Records with a count above 1 are sums and stay out of the percentiles
- Days are UTC days, as the files are cut; clock times are shown in Europe/Berlin

Facts:
- Without `--instance`, previews and agents' browsers are left out; samples are left out unless the area asks for them
- When today is in the range, the earlier period ends at the same hour
- A commit baseline looks back 90 days before the range
- A group is slow under load when its p95 is 1.5 times that without loaded events; 5 events are the minimum for percentiles

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/recorder.py`](recorder.py.md)
- [`perf/store.py`](store.py.md)

## Imported by

- [`perf/bench/page.py`](bench/page.py.md)
- [`perf/browser_report.py`](browser_report.py.md)
- [`perf/follow.py`](follow.py.md)
- [`perf/moment_report.py`](moment_report.py.md)
- [`perf/report.py`](report.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Selection`](#interface-Selection) | class | ×4 | ×10 | Which records are asked for; None: all, for `instance` all but `INSTANCES_LEFT_OUT` unless `is_every_instance`. | `perf/report_parts.py:38-73` |
| [`format_bytes`](#interface-format_bytes) | function | ×4 | ×14 |  | `perf/report_parts.py:220-227` |
| [`format_count`](#interface-format_count) | function | ×4 | ×10 |  | `perf/report_parts.py:230-231` |
| [`format_ms`](#interface-format_ms) | function | ×4 | ×23 |  | `perf/report_parts.py:208-217` |
| [`format_table`](#interface-format_table) | function | ×4 | ×7 | Align cells into lines, the column names first. | `perf/report_parts.py:240-248` |
| [`no_records_text`](#interface-no_records_text) | function | ×4 | ×6 |  | `perf/report_parts.py:170-171` |
| [`INTERACTION_AREA`](#interface-INTERACTION_AREA) | constant | ×3 | ×5 |  | `perf/report_parts.py:21` |
| [`broken_lines_line`](#interface-broken_lines_line) | function | ×3 | ×4 |  | `perf/report_parts.py:200-201` |
| [`format_change`](#interface-format_change) | function | ×3 | ×6 |  | `perf/report_parts.py:234-237` |
| [`range_text`](#interface-range_text) | function | ×3 | ×3 | Name the UTC days from `start` to `end`, both included, and when they begin and end for the reader. | `perf/report_parts.py:174-179` |
| [`shown_of`](#interface-shown_of) | function | ×3 | ×8 |  | `perf/report_parts.py:204-205` |
| [`Baseline`](#interface-Baseline) | class | ×2 | ×3 | The earlier records the figures are compared with; sums compare only between periods of equal length. | `perf/report_parts.py:77-82` |
| [`MACHINE_SAMPLE_AREA`](#interface-MACHINE_SAMPLE_AREA) | constant | ×2 | ×3 |  | `perf/report_parts.py:23` |
| [`MIN_EVENTS_FOR_PERCENTILES`](#interface-MIN_EVENTS_FOR_PERCENTILES) | constant | ×2 | ×2 |  | `perf/report_parts.py:31` |
| [`SAMPLE_REACH`](#interface-SAMPLE_REACH) | constant | ×2 | ×7 |  | `perf/report_parts.py:29` |
| [`add_range_arguments`](#interface-add_range_arguments) | function | ×2 | ×2 |  | `perf/report_parts.py:251-254` |
| [`baseline_line`](#interface-baseline_line) | function | ×2 | ×2 |  | `perf/report_parts.py:191-197` |
| [`clock_text`](#interface-clock_text) | function | ×2 | ×6 | Format a time for the reader; CET or CEST tells apart the hour that comes twice in autumn. | `perf/report_parts.py:186-188` |
| [`compare`](#interface-compare) | function | ×2 | ×2 | Add to each group its earlier figures as `earlier_&lt;figure>`, null for a group that is new. | `perf/report_parts.py:154-157` |
| [`complete_range`](#interface-complete_range) | function | ×2 | ×2 | Fill in the days that were not given, and refuse a range that ends before it starts. | `perf/report_parts.py:257-262` |
| [`measure_groups`](#interface-measure_groups) | function | ×2 | ×4 | Reduce records to one row per area and name: sums, percentiles, and p95 without the events under load. | `perf/report_parts.py:118-141` |
| [`rank_by_p95`](#interface-rank_by_p95) | function | ×2 | ×4 | Sort by p95, groups of too few events last: their p95 is just their slowest event. | `perf/report_parts.py:160-163` |
| [`select_records`](#interface-select_records) | function | ×2 | ×3 | Return the asked records from `start` to `end` and the earlier ones, or those of a commit, to compare them with. | `perf/report_parts.py:85-90` |
| [`READER_ZONE`](#interface-READER_ZONE) | constant | ×1 | ×2 |  | `perf/report_parts.py:19` |
| [`SAMPLE_AREA`](#interface-SAMPLE_AREA) | constant | ×1 | ×1 |  | `perf/report_parts.py:22` |
| [`SAMPLE_SCHEMA`](#interface-SAMPLE_SCHEMA) | constant | ×1 | ×1 |  | `perf/report_parts.py:34` |
| [`instance_text`](#interface-instance_text) | function | ×1 | ×1 |  | `perf/report_parts.py:166-167` |
| [`is_of_instance`](#interface-is_of_instance) | function | ×1 | ×1 | Tell the records of an instance; None: of all but previews and agents' browsers. | `perf/report_parts.py:111-115` |
| [`start_of_day`](#interface-start_of_day) | function | ×1 | ×2 |  | `perf/report_parts.py:182-183` |
| [`COMMIT_LOOKBACK_DAYS`](#interface-COMMIT_LOOKBACK_DAYS) | constant | ×0 | ×0 |  | `perf/report_parts.py:16` |
| [`GROUP_KEYS`](#interface-GROUP_KEYS) | constant | ×0 | ×0 |  | `perf/report_parts.py:33` |
| [`INSTANCES`](#interface-INSTANCES) | constant | ×0 | ×0 |  | `perf/report_parts.py:25` |
| [`INSTANCES_LEFT_OUT`](#interface-INSTANCES_LEFT_OUT) | constant | ×0 | ×0 |  | `perf/report_parts.py:26` |
| [`SLOW_UNDER_LOAD_FACTOR`](#interface-SLOW_UNDER_LOAD_FACTOR) | constant | ×0 | ×0 |  | `perf/report_parts.py:30` |

<a id="interface-Selection"></a>

**`Selection`** · `perf/report_parts.py:38-73` · class · ×4 files · ×10 uses

```python
class Selection
```

Which records are asked for; None: all, for `instance` all but `INSTANCES_LEFT_OUT` unless `is_every_instance`.

<a id="interface-format_bytes"></a>

**`format_bytes`** · `perf/report_parts.py:220-227` · function · ×4 files · ×14 uses

```python
def format_bytes(size: float | None) -> str
```

<a id="interface-format_count"></a>

**`format_count`** · `perf/report_parts.py:230-231` · function · ×4 files · ×10 uses

```python
def format_count(count: float | None) -> str
```

<a id="interface-format_ms"></a>

**`format_ms`** · `perf/report_parts.py:208-217` · function · ×4 files · ×23 uses

```python
def format_ms(ms: float | None) -> str
```

<a id="interface-format_table"></a>

**`format_table`** · `perf/report_parts.py:240-248` · function · ×4 files · ×7 uses

```python
def format_table(columns: Sequence[str], rows: Sequence[Sequence[str]], left_aligned: set[int]) -> list[str]
```

Align cells into lines, the column names first.

<a id="interface-no_records_text"></a>

**`no_records_text`** · `perf/report_parts.py:170-171` · function · ×4 files · ×6 uses

```python
def no_records_text(start: date, end: date, subject: str) -> str
```

<a id="interface-INTERACTION_AREA"></a>

**`INTERACTION_AREA`** · `perf/report_parts.py:21` · constant · ×3 files · ×5 uses

```python
INTERACTION_AREA
```

<a id="interface-broken_lines_line"></a>

**`broken_lines_line`** · `perf/report_parts.py:200-201` · function · ×3 files · ×4 uses

```python
def broken_lines_line(start: date, end: date) -> str
```

<a id="interface-format_change"></a>

**`format_change`** · `perf/report_parts.py:234-237` · function · ×3 files · ×6 uses

```python
def format_change(new: float | None, old: float | None) -> str
```

<a id="interface-range_text"></a>

**`range_text`** · `perf/report_parts.py:174-179` · function · ×3 files · ×3 uses

```python
def range_text(start: date, end: date) -> str
```

Name the UTC days from `start` to `end`, both included, and when they begin and end for the reader.

<a id="interface-shown_of"></a>

**`shown_of`** · `perf/report_parts.py:204-205` · function · ×3 files · ×8 uses

```python
def shown_of(shown: pl.DataFrame, found: pl.DataFrame) -> str
```

<a id="interface-Baseline"></a>

**`Baseline`** · `perf/report_parts.py:77-82` · class · ×2 files · ×3 uses

```python
class Baseline
```

The earlier records the figures are compared with; sums compare only between periods of equal length.

<a id="interface-MACHINE_SAMPLE_AREA"></a>

**`MACHINE_SAMPLE_AREA`** · `perf/report_parts.py:23` · constant · ×2 files · ×3 uses

```python
MACHINE_SAMPLE_AREA
```

<a id="interface-MIN_EVENTS_FOR_PERCENTILES"></a>

**`MIN_EVENTS_FOR_PERCENTILES`** · `perf/report_parts.py:31` · constant · ×2 files · ×2 uses

```python
MIN_EVENTS_FOR_PERCENTILES
```

<a id="interface-SAMPLE_REACH"></a>

**`SAMPLE_REACH`** · `perf/report_parts.py:29` · constant · ×2 files · ×7 uses

```python
SAMPLE_REACH
```

<a id="interface-add_range_arguments"></a>

**`add_range_arguments`** · `perf/report_parts.py:251-254` · function · ×2 files · ×2 uses

```python
def add_range_arguments(parser: argparse.ArgumentParser, default_days: int) -> None
```

<a id="interface-baseline_line"></a>

**`baseline_line`** · `perf/report_parts.py:191-197` · function · ×2 files · ×2 uses

```python
def baseline_line(baseline: Baseline, selection: Selection) -> str
```

<a id="interface-clock_text"></a>

**`clock_text`** · `perf/report_parts.py:186-188` · function · ×2 files · ×6 uses

```python
def clock_text(at: datetime) -> str
```

Format a time for the reader; CET or CEST tells apart the hour that comes twice in autumn.

<a id="interface-compare"></a>

**`compare`** · `perf/report_parts.py:154-157` · function · ×2 files · ×2 uses

```python
def compare(figures: pl.DataFrame, earlier_figures: pl.DataFrame) -> pl.DataFrame
```

Add to each group its earlier figures as `earlier_<figure>`, null for a group that is new.

<a id="interface-complete_range"></a>

**`complete_range`** · `perf/report_parts.py:257-262` · function · ×2 files · ×2 uses

```python
def complete_range(parser: argparse.ArgumentParser, options: argparse.Namespace, default_days: int) -> None
```

Fill in the days that were not given, and refuse a range that ends before it starts.

<a id="interface-measure_groups"></a>

**`measure_groups`** · `perf/report_parts.py:118-141` · function · ×2 files · ×4 uses

```python
def measure_groups(records: pl.LazyFrame, samples: pl.DataFrame) -> pl.DataFrame
```

Reduce records to one row per area and name: sums, percentiles, and p95 without the events under load.

A long event counts as under load when the machine was loaded at its end; one without a sample does not.

<a id="interface-rank_by_p95"></a>

**`rank_by_p95`** · `perf/report_parts.py:160-163` · function · ×2 files · ×4 uses

```python
def rank_by_p95(figures: pl.DataFrame) -> pl.DataFrame
```

Sort by p95, groups of too few events last: their p95 is just their slowest event.

<a id="interface-select_records"></a>

**`select_records`** · `perf/report_parts.py:85-90` · function · ×2 files · ×3 uses

```python
def select_records(start: date, end: date, selection: Selection, against_commit: str | None = None) -> tuple[pl.LazyFrame, Baseline]
```

Return the asked records from `start` to `end` and the earlier ones, or those of a commit, to compare them with.

<a id="interface-READER_ZONE"></a>

**`READER_ZONE`** · `perf/report_parts.py:19` · constant · ×1 files · ×2 uses

```python
READER_ZONE
```

<a id="interface-SAMPLE_AREA"></a>

**`SAMPLE_AREA`** · `perf/report_parts.py:22` · constant · ×1 files · ×1 uses

```python
SAMPLE_AREA
```

<a id="interface-SAMPLE_SCHEMA"></a>

**`SAMPLE_SCHEMA`** · `perf/report_parts.py:34` · constant · ×1 files · ×1 uses

```python
SAMPLE_SCHEMA
```

<a id="interface-instance_text"></a>

**`instance_text`** · `perf/report_parts.py:166-167` · function · ×1 files · ×1 uses

```python
def instance_text(instance: str | None) -> str
```

<a id="interface-is_of_instance"></a>

**`is_of_instance`** · `perf/report_parts.py:111-115` · function · ×1 files · ×1 uses

```python
def is_of_instance(instance: str | None) -> pl.Expr
```

Tell the records of an instance; None: of all but previews and agents' browsers.

<a id="interface-start_of_day"></a>

**`start_of_day`** · `perf/report_parts.py:182-183` · function · ×1 files · ×2 uses

```python
def start_of_day(day: date) -> datetime
```

<a id="interface-COMMIT_LOOKBACK_DAYS"></a>

**`COMMIT_LOOKBACK_DAYS`** · `perf/report_parts.py:16` · constant · ×0 files · ×0 uses

```python
COMMIT_LOOKBACK_DAYS
```

<a id="interface-GROUP_KEYS"></a>

**`GROUP_KEYS`** · `perf/report_parts.py:33` · constant · ×0 files · ×0 uses

```python
GROUP_KEYS
```

<a id="interface-INSTANCES"></a>

**`INSTANCES`** · `perf/report_parts.py:25` · constant · ×0 files · ×0 uses

```python
INSTANCES
```

<a id="interface-INSTANCES_LEFT_OUT"></a>

**`INSTANCES_LEFT_OUT`** · `perf/report_parts.py:26` · constant · ×0 files · ×0 uses

```python
INSTANCES_LEFT_OUT
```

<a id="interface-SLOW_UNDER_LOAD_FACTOR"></a>

**`SLOW_UNDER_LOAD_FACTOR`** · `perf/report_parts.py:30` · constant · ×0 files · ×0 uses

```python
SLOW_UNDER_LOAD_FACTOR
```
