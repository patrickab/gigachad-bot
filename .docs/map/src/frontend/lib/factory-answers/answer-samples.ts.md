# `src/frontend/lib/factory-answers/answer-samples.ts`

Generated example of each versioned agent-factory answer, type-checked against the copied answer types.

The agent factory (runs coding agents in the background) publishes these samples beside its answer types, so a client has realistic data to check against without a running factory. This is the frontend's copy, brought over by a sync script; the samples of waves (groups of tasks merged together), brainstorm, plan and insights share one invented plan and its wave factory/w1, though the insights name partly other tasks, and the workspace samples stand on their own.

Consumes:
- The answer types in the neighbouring answers.ts: each sample is typed, so a sample that no longer fits its type fails the type check
- The agent-factory package's src/answer-samples.ts at the commit named in line 1, copied by scripts/sync-factory-answers.sh

Provides:
- One complete sample answer per action, keyed by action name: waves.list, brainstorm.get, plans.get, insights, workspaces.get, workspaces.list

Invariants:
- Never edited by hand: rerun scripts/sync-factory-answers.sh, which overwrites it
- Imports nothing but answers.ts

Facts:
- There is no sample for map.agentView, although answers.ts types that answer too
- The bun scripts/answer-samples.ts and view-fixtures.ts named in the header belong to agent-factory: sample content is changed there and reaches this copy by the sync script once a factory release holding it is promoted
- The data is not consistent across fields: the merged wave factory/w0 still lists running and pending tasks, so it does not show what a real merged wave looks like
- The insights sample has lanes null because it covers all waves; no sample shows the single-wave scope

## Directory

- [`src/frontend/lib/factory-answers/`](../factory-answers.md)

## Imports

- [`src/frontend/lib/factory-answers/answers.ts`](answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ANSWER_SAMPLES`](#interface-ANSWER_SAMPLES) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answer-samples.ts:9-4193` |

<a id="interface-ANSWER_SAMPLES"></a>

**`ANSWER_SAMPLES`** · `src/frontend/lib/factory-answers/answer-samples.ts:9-4193` · constant · ×0 files · ×0 uses

```ts
export const ANSWER_SAMPLES: {
  "waves.list": WavesListAnswer;
  "brainstorm.get": BrainstormAnswer;
  "plans.get": PlanAnswer;
  insights: Insights;
  "workspaces.get": WorkspaceView;
  "workspaces.list": WorkspacesListAnswer;
}
```
