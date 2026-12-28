# `packages/agent-factory/src/answer-shapes.json`

Committed JSON shape of each versioned answer the factory publishes to clients, to notice breaking changes.

Clients outside the factory read its answers as plain JSON. This file records, per answer and its version, the key paths and the JSON types found there, so a removed or retyped path shows up as a break that needs a new version number.

Consumes:
- The published sample answers in answer-samples.ts, whose versions and key paths it records

Provides:
- The reference shape per published answer: a key path (`[]` marks an array's items) mapped to its JSON types joined by `|`

Invariants:
- A removed or retyped key path comes with a raised version of that answer
- waves.list nests the whole of brainstorm.get under `brainstorm`, so a break of the latter changes both entries

Facts:
- The types are narrower than the TypeScript ones: a nullable number can stand here as only `null`, so read answers.ts and generated-answers.ts for what a field may hold
- A workspace's `releasesAt` stands here as `string`, while its schema documents it as always null
- Objects keyed by role, provider or event kind list only some of the possible keys: insights has no architect under `roles`
- An array listed without a `[]` path has no recorded item shape
- The workspace view is recorded three times: in workspaces.get, workspaces.list and waves.list
- workspaces.list has its own entry here although its version is the one of workspaces.get
- map.agentView has no entry: it is not a versioned answer
- `brainstorm.get slim` is no action but the shape of `brainstorm.get` with `slim`, under the version of `brainstorm.get`
- Records by id list the sample's ids as path parts, e.g. `settledPlans.plan-1.key`

## Directory

- [`packages/agent-factory/src/`](../src.md)
