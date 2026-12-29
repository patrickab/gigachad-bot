# `skills/analyze-performance/sections/conversation.md`

Part of the performance skill on opening, scrolling and streaming a session or chat.

Consumes:
- Browser and transcript request records, `perf.bench.open_session` and `perf.bench.page`

Provides:
- What to look at, the frontend source files, dated baselines and behaviour already known

Facts:
- The newest transcript page loads first and the rest about 1 s later on purpose: do not remove the second read
- The last 4 closed sessions stay subscribed for 10 min, so returning and cold opening are measured apart
- Agents' browsers and previews draw a still background and do not show the animated one's cost

## Directory

- [`skills/analyze-performance/sections/`](../sections.md)
