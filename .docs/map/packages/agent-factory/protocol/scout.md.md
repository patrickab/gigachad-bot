# `packages/agent-factory/protocol/scout.md`

Factory instructions for scouts, the read-only agents that answer a question on the code with a report.

Consumes:
- The map's index, the views in the brief and the tools `map_read` and `submit_report`

Provides:
- The scout's order of work: map first, then code, then the report
- That code is read for what the map does not answer, what the brief asks to check and what the caller would rest a decision on
- The section form of a scout's report, which a `## Report form` in the brief replaces whole

Facts:
- The rules for writing map entries are not here but in `protocol/scout-notes.md`, which a scout that may not write the map is not given
- Scouts start no scouts
- Every section name must stand on its own line, else loading `src/agents/prompts.ts` throws

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
