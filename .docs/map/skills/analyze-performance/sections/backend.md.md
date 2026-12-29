# `skills/analyze-performance/sections/backend.md`

Part of the performance skill on slow routes, engine calls and blocked event loops.

Consumes:
- Performance records read with `perf.store`

Provides:
- Which record area covers which hop from backend over genai-host to the Pi service, a query for what ran during the longest stall, and the source files

Facts:
- What overlaps a stall is a suspect, not the cause
- No benchmark covers routes in general
- Agents' work outside the app is in no record but slows every request: see `load`

## Directory

- [`skills/analyze-performance/sections/`](../sections.md)
