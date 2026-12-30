# `src/frontend/lib/factory-answers/answer-samples.ts`

Generated example of each versioned agent-factory answer, type-checked against the copied answer types.

The agent factory (runs coding agents in the background) publishes these samples beside its answer types, so a client has realistic data to check against without a running factory. This is the frontend's copy; the samples of waves (groups of tasks merged together), brainstorm, plan, insights and exported figures share one invented plan and its wave factory/w1, though the insights name partly other tasks, the review exports use review ids of the exported figures, and the workspace samples stand on their own.

Consumes:
- The answer types in the neighbouring answers.ts: a sample that no longer fits its type fails the type check
- packages/agent-factory/src/answer-samples.ts of the same checkout, copied whole below a header line naming it

Provides:
- One complete sample answer per action, keyed by action name: waves.list, brainstorm.get, brainstorm.details, plans.get, insights, workspaces.get, workspaces.list, figures.export, reviews.findings, reviews.texts

Invariants:
- Never edited here: scripts/sync-factory-answers.sh overwrites it, and the `openapi` gate step fails while it differs from its source
- Imports nothing but answers.ts

Facts:
- There is no sample for map.agentView, although answers.ts types that answer too, and none of a waves.list answer in parts
- The bun scripts/answer-samples.ts and view-fixtures.ts named in the header belong to agent-factory: sample content is changed there
- The data is not consistent across fields: the wave list's merged wave factory/w0 still lists running and pending tasks
- The insights sample has lanes null because it covers all waves; no sample shows the single-wave scope
- `brainstorm.get slim` is a second sample of brainstorm.get, asked with `foldEnded`

## Directory

- [`src/frontend/lib/factory-answers/`](../factory-answers.md)

## Imports

- [`src/frontend/lib/factory-answers/answers.ts`](answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ANSWER_SAMPLES`](#interface-ANSWER_SAMPLES) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answer-samples.ts:9-5876` |

<a id="interface-ANSWER_SAMPLES"></a>

**`ANSWER_SAMPLES`** · `src/frontend/lib/factory-answers/answer-samples.ts:9-5876` · constant · ×0 files · ×0 uses

```ts
export const ANSWER_SAMPLES: {
  "waves.list": WavesListAnswer;
  "brainstorm.get": BrainstormAnswer;
  "brainstorm.get slim": BrainstormSlimAnswer;
  "brainstorm.details": BrainstormDetails;
  "plans.get": PlanAnswer;
  insights: Insights;
  "workspaces.get": WorkspaceView;
  "workspaces.list": WorkspacesListAnswer;
  "figures.export": FiguresExport;
  "reviews.findings": ReviewFindingsExport;
  "reviews.texts": ReviewTextsExport;
}
```
