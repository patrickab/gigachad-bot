# `db/schema/0029_usage_records.sql`

Stores token and cost usage of the coding agents on the host, as the data behind the usage dashboard.

Usage is read from the session files of Pi, OMP, Claude Code and Codex. The data passes three stages: which files were read, one row per model request, and daily sums, from which the reports take their figures.

Consumes:
- Session files, read again only when their size, time or the parser's version changed

Provides:
- Daily sums per provider, model, project and session

Invariants:
- A request that sits in several files counts once in the daily sums; the request rows hold it once per file, so summing those counts it repeatedly
- Written only by the usage report library's refresh

Facts:
- Prices are fixed when a file is parsed: new rates reach old rows only when the parser version is raised or their file changes and is parsed again
- A cost of 0 can mean unpriced: the quality field tells reported, computed and unpriced costs apart
- A day is a local day, and only days whose files changed are summed again, or all of them when the daily table is empty

## Directory

- [`db/schema/`](../schema.md)
