# `perf/README.md`

Explains the performance records and factory records: what is kept, where it lies, how to read, report and measure.

Consumes:
- The `perf` package's recorders, stores, reports, benchmarks, factory export, review records, tool call records and session clean-up, which it describes

Provides:
- The guide to read before measuring or finding a bottleneck
- How to read single figures, such as what each spare outcome of a session start means
- The guide to the factory records (rows of what the agent factory did): when they are exported and how to read them, only through `perf.factory_records`
- The guide to the review and translation tables: what each row is, whether the factory or the app's database supplies it, and how to join them
- The guide to the tool call records of every Pi session, and to the command that removes old tool output from session files: which sessions it empties and what stays

Facts:
- Records of all instances of a machine share one folder; finished days are compacted to Parquet under `days/`, the current day stays as JSON lines under `raw/`, so a query of `days/` alone misses today
- A session started without a spare starts its process behind the answer of its creation, so `session` `start` does not contain that time
- Factory records are not performance records: they are kept for good in a folder of their own, which `GIGACHAD_PERF_DIR` does not move and compaction never touches
- The review and translation tables except workspace reviews, and the tool call texts, contain prompts, commands or code; deleting a session or a wave does not delete the review and translation rows
- `python -m perf.session_cleanup` only counts; with `--delete` it removes tool output from Pi's session files for good
- Long frames the page slept through are left out only in records from 2026-12-31 on, so a comparison across that change has to leave them out on both sides
- Older phone records count tool calls and other transcript items in a session's size class, so their size classes do not compare with newer ones

## Directory

- [`perf/`](../perf.md)
