# `skills/analyze-performance/sections/search.md`

Part of the performance skill on the pickers and on search over sessions, chats and files.

Consumes:
- Picker and `search` records and `perf.bench.search`

Provides:
- The phases of a session search, the source files, dated baselines and ideas ruled out by measurement

Facts:
- Over localhost the benchmark searches only a handful of sessions: judge large numbers by production records
- Parsing runs on the engine's one thread, so a stall there delays every running session
- Ruled out: a Rust rewrite of search and a prefilter for chat search

## Directory

- [`skills/analyze-performance/sections/`](../sections.md)
