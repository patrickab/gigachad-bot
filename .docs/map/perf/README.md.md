# `perf/README.md`

Explains the performance records: what is recorded, where they lie, how to report, benchmark and add measurements.

Consumes:
- The `perf` package's recorders, stores, reports and benchmarks, which it describes

Provides:
- The guide to read before measuring or finding a bottleneck

Facts:
- Records of all instances of a machine share one folder; finished days are compacted to Parquet under `days/`, the current day stays as JSON lines under `raw/`, so a query of `days/` alone misses today
- A session's process start runs behind the answer of its creation, so `session` `start` does not contain it

## Directory

- [`perf/`](../perf.md)
