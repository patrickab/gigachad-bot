# `skills/analyze-factory/sections/context.md`

Part of the factory analysis skill on agents' prompt size, context growth and cache use.

Consumes:
- The frames of `frames.py`, `factory map.agentView` and `factory plans.report`

Provides:
- Queries for launch context per role, cache share, peak context and cache writes
- How to read them, dated baselines and the factory source that decides what an agent gets

Facts:
- The `uncached` figure in the text is nearly 0 and leaves out cache writes, which cost more than plain input
- Launch figures are characters while the map view counts tokens
- The launch context covers all time, also launches before a prompt changed

## Directory

- [`skills/analyze-factory/sections/`](../sections.md)
