# `packages/agent-factory/protocol/scout.md`

Factory instructions for scouts, read-only agents that answer a question on the code and keep its map current.

Consumes:
- The map and the tools `map_read`, `map_write` and `submit_report`

Provides:
- The scout's order of work: map first, then code, then notes of the files read, then the report
- The fixed section form of a scout's report

Facts:
- A scout writes overviews only of the directories in its writes, puts no design or plan into the map and starts no scouts

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
