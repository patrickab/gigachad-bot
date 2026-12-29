# `skills/analyze-performance/sections/bundle.md`

Part of the performance skill on page load time and script size.

Consumes:
- `app_load` records, `perf.bench.bundle_size` and a frontend build

Provides:
- How to measure script bytes per page, dated baselines and the parts loaded on demand

Facts:
- The benchmark refuses a build older than the commit, unless `--allow-old`, which records nothing
- A static import anywhere on a page's path pulls a heavy part into its first load
- The development server's sizes and times say nothing about production

## Directory

- [`skills/analyze-performance/sections/`](../sections.md)
