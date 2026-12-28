# `perf/README.md`

Explains the performance records and factory records: what is kept, where it lies, how to read, report and measure.

Consumes:
- The `perf` package's recorders, stores, reports, benchmarks, factory export and review records, which it describes

Provides:
- The guide to read before measuring or finding a bottleneck
- The guide to the factory records (rows of what the agent factory did): when they are exported and how to read them, only through `perf.factory_records`
- The guide to the review and translation tables: what each row is, whether the factory or the app's database supplies it, and how to join them

Facts:
- Records of all instances of a machine share one folder; finished days are compacted to Parquet under `days/`, the current day stays as JSON lines under `raw/`, so a query of `days/` alone misses today
- A session's process start runs behind the answer of its creation, so `session` `start` does not contain it
- Factory records are not performance records: they are kept for good in a folder of their own, which `GIGACHAD_PERF_DIR` does not move and compaction never touches
- The review and translation tables except workspace reviews contain prompts and code, and deleting a session or a wave does not delete their rows

## Directory

- [`perf/`](../perf.md)
