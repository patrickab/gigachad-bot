# `skills/analyze-performance/sections/session-start.md`

Part of the performance skill on how long starting an agent session takes.

A spare is a session prepared ahead of time, which makes a start much faster when one is there.

Consumes:
- `session` and browser records and `perf.bench.session_start`

Provides:
- The parts of a start, a query by spare use, the source files and dated baselines

Facts:
- The benchmark creates and deletes real sessions and takes a real worktree
- Spares exist only where a session was started recently or its start announced, so repeated starts include cold ones
- A preview prepares no spares and runs the installed factory release, so it shows neither an announced start nor a factory change

## Directory

- [`skills/analyze-performance/sections/`](../sections.md)
