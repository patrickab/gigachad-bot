# `skills/analyze-performance/sections/data-transfer.md`

Part of the performance skill on bytes sent, polling and repeated reads.

Consumes:
- `http.request` and `ws.sent` records

Provides:
- A query for bytes per route and socket message, the polling source files and the order in which to decide on a fix

Facts:
- HTTP bytes are counted compressed and socket bytes uncompressed: never rank them against each other
- `ws.sent` is summed per minute, so read totals, not percentiles
- A 304 still costs the server's whole work

## Directory

- [`skills/analyze-performance/sections/`](../sections.md)
