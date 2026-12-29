# `perf/store.py`

Reads the stored performance records and daily summaries as polars frames, raw and compacted alike.

Every report and benchmark that reads measurements goes through it, so none needs to know whether a day is still raw JSON lines or already Parquet.

Consumes:
- Raw, record and summary files below the recording folder

Provides:
- Records and summaries for a range of days, with a fixed schema
- The file layout of a day and the summary rule that compaction writes

Invariants:
- A record is neither missed nor doubled while compaction runs: raw lines are read first, and sources already in Parquet are dropped from them
- Serving processes must not import it: polars costs memory and start time

Facts:
- A line without time, area or name counts as broken and is skipped
- Raw lines are read into memory as soon as a scan is built
- Days without a stored summary are summarized from their records on each read
- A missing column in an older Parquet file reads as null

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/recorder.py`](recorder.py.md)

## Imported by

- [`perf/bench/page.py`](bench/page.py.md)
- [`perf/browser_report.py`](browser_report.py.md)
- [`perf/compact.py`](compact.py.md)
- [`perf/follow.py`](follow.py.md)
- [`perf/moment_report.py`](moment_report.py.md)
- [`perf/report.py`](report.py.md)
- [`perf/report_parts.py`](report_parts.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`count_broken_lines`](#interface-count_broken_lines) | function | ×1 | ×1 | Count the raw lines from `start` to `end`, both included, that hold no readable record. | `perf/store.py:78-80` |
| [`day_records_path`](#interface-day_records_path) | function | ×1 | ×2 |  | `perf/store.py:48-49` |
| [`day_summary_path`](#interface-day_summary_path) | function | ×1 | ×2 |  | `perf/store.py:52-53` |
| [`raw_day_dir`](#interface-raw_day_dir) | function | ×1 | ×3 |  | `perf/store.py:44-45` |
| [`raw_days`](#interface-raw_days) | function | ×1 | ×1 | Return the days that have raw files, oldest first. | `perf/store.py:56-58` |
| [`scan_records`](#interface-scan_records) | function | ×1 | ×1 | Read the records written from `start` to `end`, both included. | `perf/store.py:61-70` |
| [`summarize`](#interface-summarize) | function | ×1 | ×1 | Reduce records to one row per day, instance, commit, area and name; percentiles over `ms`. | `perf/store.py:95-104` |
| [`LINE_SCHEMA`](#interface-LINE_SCHEMA) | constant | ×0 | ×0 |  | `perf/store.py:14-28` |
| [`RECORD_SCHEMA`](#interface-RECORD_SCHEMA) | constant | ×0 | ×0 |  | `perf/store.py:29` |
| [`SUMMARY_KEYS`](#interface-SUMMARY_KEYS) | constant | ×0 | ×0 |  | `perf/store.py:30` |
| [`SUMMARY_SCHEMA`](#interface-SUMMARY_SCHEMA) | constant | ×0 | ×0 |  | `perf/store.py:31-41` |
| [`scan_raw_day`](#interface-scan_raw_day) | function | ×0 | ×0 | Read the raw lines of a day, leaving out broken ones. | `perf/store.py:73-75` |
| [`scan_summary`](#interface-scan_summary) | function | ×0 | ×0 | Read the daily summaries from `start` to `end`, both included, also of days whose records are gone. | `perf/store.py:83-92` |
| [`sum_or_null`](#interface-sum_or_null) | function | ×0 | ×0 | Sum a column; null, not 0, when no record has a value. | `perf/store.py:107-109` |

<a id="interface-count_broken_lines"></a>

**`count_broken_lines`** · `perf/store.py:78-80` · function · ×1 files · ×1 uses

```python
def count_broken_lines(start: date, end: date) -> int
```

Count the raw lines from `start` to `end`, both included, that hold no readable record.

<a id="interface-day_records_path"></a>

**`day_records_path`** · `perf/store.py:48-49` · function · ×1 files · ×2 uses

```python
def day_records_path(day: date) -> Path
```

<a id="interface-day_summary_path"></a>

**`day_summary_path`** · `perf/store.py:52-53` · function · ×1 files · ×2 uses

```python
def day_summary_path(day: date) -> Path
```

<a id="interface-raw_day_dir"></a>

**`raw_day_dir`** · `perf/store.py:44-45` · function · ×1 files · ×3 uses

```python
def raw_day_dir(day: date) -> Path
```

<a id="interface-raw_days"></a>

**`raw_days`** · `perf/store.py:56-58` · function · ×1 files · ×1 uses

```python
def raw_days() -> list[date]
```

Return the days that have raw files, oldest first.

<a id="interface-scan_records"></a>

**`scan_records`** · `perf/store.py:61-70` · function · ×1 files · ×1 uses

```python
def scan_records(start: date, end: date) -> pl.LazyFrame
```

Read the records written from `start` to `end`, both included.

<a id="interface-summarize"></a>

**`summarize`** · `perf/store.py:95-104` · function · ×1 files · ×1 uses

```python
def summarize(records: pl.LazyFrame) -> pl.LazyFrame
```

Reduce records to one row per day, instance, commit, area and name; percentiles over `ms`.

<a id="interface-LINE_SCHEMA"></a>

**`LINE_SCHEMA`** · `perf/store.py:14-28` · constant · ×0 files · ×0 uses

```python
LINE_SCHEMA
```

<a id="interface-RECORD_SCHEMA"></a>

**`RECORD_SCHEMA`** · `perf/store.py:29` · constant · ×0 files · ×0 uses

```python
RECORD_SCHEMA
```

<a id="interface-SUMMARY_KEYS"></a>

**`SUMMARY_KEYS`** · `perf/store.py:30` · constant · ×0 files · ×0 uses

```python
SUMMARY_KEYS
```

<a id="interface-SUMMARY_SCHEMA"></a>

**`SUMMARY_SCHEMA`** · `perf/store.py:31-41` · constant · ×0 files · ×0 uses

```python
SUMMARY_SCHEMA
```

<a id="interface-scan_raw_day"></a>

**`scan_raw_day`** · `perf/store.py:73-75` · function · ×0 files · ×0 uses

```python
def scan_raw_day(day: date) -> pl.LazyFrame
```

Read the raw lines of a day, leaving out broken ones.

<a id="interface-scan_summary"></a>

**`scan_summary`** · `perf/store.py:83-92` · function · ×0 files · ×0 uses

```python
def scan_summary(start: date, end: date) -> pl.LazyFrame
```

Read the daily summaries from `start` to `end`, both included, also of days whose records are gone.

<a id="interface-sum_or_null"></a>

**`sum_or_null`** · `perf/store.py:107-109` · function · ×0 files · ×0 uses

```python
def sum_or_null(column: str) -> pl.Expr
```

Sum a column; null, not 0, when no record has a value.
