# `packages/agent-factory/src/answer-shapes.json`

Committed snapshot of the JSON shape of each answer the factory publishes to clients, to notice breaking changes.

Clients outside the factory read its answers as plain JSON. This file records, per published answer and its version, every key path and the JSON types seen there, so a removed or retyped path shows up as a break that needs a new version number.

Consumes:
- The answer versions and types declared in answers.ts, whose shapes it mirrors

Provides:
- The reference shape per published answer: a key path (`[]` marks an array's items) mapped to its JSON types joined by `|`

Invariants:
- A removed or retyped key path comes with a raised version of that answer
- The shape of waves.list nests the whole of brainstorm.get, so a break of the latter changes both entries

Facts:
- The types are narrower than the TypeScript ones: a nullable number can stand here as only `null`, so read answers.ts for what a field may hold
- An array listed without a `[]` path has no recorded item shape
- workspaces.list has its own entry here although its version is the one of workspaces.get
- map.agentView has no entry: it is not a versioned answer

## Directory

- [`packages/agent-factory/src/`](../src.md)
