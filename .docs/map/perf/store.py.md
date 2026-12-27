# `perf/store.py`

Read performance records: the one way reports, compaction, benchmarks and own analyses get at them.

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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`count_broken_lines`](#interface-count_broken_lines) | function | ×1 | ×1 | Count the raw lines from `start` to `end`, both included, that hold no readable record. | `perf/store.py:84-86` |
| [`day_records_path`](#interface-day_records_path) | function | ×1 | ×2 | Return the Parquet file of a compacted day. | `perf/store.py:53-55` |
| [`day_summary_path`](#interface-day_summary_path) | function | ×1 | ×2 | Return the Parquet file of a day's stored summary. | `perf/store.py:58-60` |
| [`raw_day_dir`](#interface-raw_day_dir) | function | ×1 | ×3 | Return the folder of the raw files written on a UTC day. | `perf/store.py:48-50` |
| [`raw_days`](#interface-raw_days) | function | ×1 | ×1 | Return the days that have raw files, oldest first. | `perf/store.py:63-65` |
| [`scan_records`](#interface-scan_records) | function | ×1 | ×1 | Read the records written from `start` to `end`, both included, from compacted days and raw lines. | `perf/store.py:68-76` |
| [`summarize`](#interface-summarize) | function | ×1 | ×1 | Reduce records to one row per day, instance, commit, area and name; percentiles over `ms`. | `perf/store.py:98-107` |
| [`LINE_SCHEMA`](#interface-LINE_SCHEMA) | constant | ×0 | ×0 |  | `perf/store.py:18-32` |
| [`RECORD_SCHEMA`](#interface-RECORD_SCHEMA) | constant | ×0 | ×0 |  | `perf/store.py:33` |
| [`SUMMARY_KEYS`](#interface-SUMMARY_KEYS) | constant | ×0 | ×0 |  | `perf/store.py:34` |
| [`SUMMARY_SCHEMA`](#interface-SUMMARY_SCHEMA) | constant | ×0 | ×0 |  | `perf/store.py:35-45` |
| [`scan_raw_day`](#interface-scan_raw_day) | function | ×0 | ×0 | Read the raw lines of a day, leaving out broken ones. | `perf/store.py:79-81` |
| [`scan_summary`](#interface-scan_summary) | function | ×0 | ×0 | Read the stored summaries from `start` to `end`, both included, and summarize the days without one. | `perf/store.py:89-95` |

<a id="interface-count_broken_lines"></a>

**`count_broken_lines`** · `perf/store.py:84-86` · function · ×1 files · ×1 uses

```python
def count_broken_lines(start: date, end: date) -> int
```

Count the raw lines from `start` to `end`, both included, that hold no readable record.

<a id="interface-day_records_path"></a>

**`day_records_path`** · `perf/store.py:53-55` · function · ×1 files · ×2 uses

```python
def day_records_path(day: date) -> Path
```

Return the Parquet file of a compacted day.

<a id="interface-day_summary_path"></a>

**`day_summary_path`** · `perf/store.py:58-60` · function · ×1 files · ×2 uses

```python
def day_summary_path(day: date) -> Path
```

Return the Parquet file of a day's stored summary.

<a id="interface-raw_day_dir"></a>

**`raw_day_dir`** · `perf/store.py:48-50` · function · ×1 files · ×3 uses

```python
def raw_day_dir(day: date) -> Path
```

Return the folder of the raw files written on a UTC day.

<a id="interface-raw_days"></a>

**`raw_days`** · `perf/store.py:63-65` · function · ×1 files · ×1 uses

```python
def raw_days() -> list[date]
```

Return the days that have raw files, oldest first.

<a id="interface-scan_records"></a>

**`scan_records`** · `perf/store.py:68-76` · function · ×1 files · ×1 uses

```python
def scan_records(start: date, end: date) -> pl.LazyFrame
```

Read the records written from `start` to `end`, both included, from compacted days and raw lines.

<a id="interface-summarize"></a>

**`summarize`** · `perf/store.py:98-107` · function · ×1 files · ×1 uses

```python
def summarize(records: pl.LazyFrame) -> pl.LazyFrame
```

Reduce records to one row per day, instance, commit, area and name; percentiles over `ms`.

<a id="interface-LINE_SCHEMA"></a>

**`LINE_SCHEMA`** · `perf/store.py:18-32` · constant · ×0 files · ×0 uses

```python
LINE_SCHEMA
```

<a id="interface-RECORD_SCHEMA"></a>

**`RECORD_SCHEMA`** · `perf/store.py:33` · constant · ×0 files · ×0 uses

```python
RECORD_SCHEMA
```

<a id="interface-SUMMARY_KEYS"></a>

**`SUMMARY_KEYS`** · `perf/store.py:34` · constant · ×0 files · ×0 uses

```python
SUMMARY_KEYS
```

<a id="interface-SUMMARY_SCHEMA"></a>

**`SUMMARY_SCHEMA`** · `perf/store.py:35-45` · constant · ×0 files · ×0 uses

```python
SUMMARY_SCHEMA
```

<a id="interface-scan_raw_day"></a>

**`scan_raw_day`** · `perf/store.py:79-81` · function · ×0 files · ×0 uses

```python
def scan_raw_day(day: date) -> pl.LazyFrame
```

Read the raw lines of a day, leaving out broken ones.

<a id="interface-scan_summary"></a>

**`scan_summary`** · `perf/store.py:89-95` · function · ×0 files · ×0 uses

```python
def scan_summary(start: date, end: date) -> pl.LazyFrame
```

Read the stored summaries from `start` to `end`, both included, and summarize the days without one.
