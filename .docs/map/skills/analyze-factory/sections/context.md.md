# `skills/analyze-factory/sections/context.md`

Part of the factory analysis skill on agents' prompt size, context growth, cache use and use of the repository map.

Consumes:
- The frames of `frames.py`, `factory map.agentView` and `factory plans.report`
- The map-use log files of the memory store and of Pi's agent folder

Provides:
- Queries for launch context per role, cache share, peak context and cache writes
- A query over all map-use log files: which run held or loaded which folder or file at which level
- How to read them, dated baselines and the factory source that decides what an agent gets

Facts:
- The `uncached` figure in the text is nearly 0 and leaves out cache writes, which cost more than plain input
- Launch figures are characters while the map view counts tokens
- The launch context covers all time, also launches before a prompt changed
- The map-use log counts views, not their size; lines of older releases hold no level or run, and the query maps their fields

## Directory

- [`skills/analyze-factory/sections/`](../sections.md)
