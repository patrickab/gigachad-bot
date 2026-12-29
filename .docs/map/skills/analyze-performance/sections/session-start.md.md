# `skills/analyze-performance/sections/session-start.md`

Part of the performance skill on how long starting an agent session takes.

A spare is a session prepared ahead of time, which makes a start much faster when one is there.

Consumes:
- `session` and browser records and `perf.bench.session_start`

Provides:
- The parts of a start, a query by spare use, the source files and dated baselines

Facts:
- The benchmark creates and deletes real sessions and takes a real worktree
- Spares exist only where a session started recently and none are prepared in a preview, so repeated starts include cold ones

## Directory

- [`skills/analyze-performance/sections/`](../sections.md)
