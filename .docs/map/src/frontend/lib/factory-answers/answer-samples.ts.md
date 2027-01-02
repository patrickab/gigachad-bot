# `src/frontend/lib/factory-answers/answer-samples.ts`

Generated examples of agent-factory answers and notices, for tests to check against.

The agent factory (runs coding agents in the background) publishes these samples beside its answer types, so a client has realistic data to check against without a running factory. This is the frontend's copy. Besides answers it holds sample notices, the messages a supervising thread is woken with, for readers that parse their text.

Consumes:
- The answer types in the neighbouring answers.ts: a sample answer that no longer fits its type fails the type check
- packages/agent-factory/src/answer-samples.ts of the same checkout, copied whole below a header line naming it

Provides:
- One complete sample answer per action, keyed by action name: waves.list, brainstorm.get, brainstorm.details, plans.get, insights, workspaces.get, workspaces.list, figures.export, reviews.findings, reviews.texts
- Sample notices as the factory words them, each with its card's title and tone

Invariants:
- Never edited here: scripts/sync-factory-answers.sh overwrites it, and the `openapi` gate step fails while it differs from its source
- Imports nothing but answers.ts

Facts:
- The samples of waves (groups of tasks merged together), brainstorm, plan, insights and exported figures share one invented plan and its wave factory/w1, though the insights name partly other tasks; the workspace samples stand on their own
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
| [`ANSWER_SAMPLES`](#interface-ANSWER_SAMPLES) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answer-samples.ts:10-5877` |
| [`NOTICE_SAMPLES`](#interface-NOTICE_SAMPLES) | constant | ×0 | ×0 | Notices as a thread is woken with them, beside their cards' titles and tones. | `src/frontend/lib/factory-answers/answer-samples.ts:5880-5986` |

<a id="interface-ANSWER_SAMPLES"></a>

**`ANSWER_SAMPLES`** · `src/frontend/lib/factory-answers/answer-samples.ts:10-5877` · constant · ×0 files · ×0 uses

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

<a id="interface-NOTICE_SAMPLES"></a>

**`NOTICE_SAMPLES`** · `src/frontend/lib/factory-answers/answer-samples.ts:5880-5986` · constant · ×0 files · ×0 uses

```ts
export const NOTICE_SAMPLES: { brief: string; title: string; tone: "attention" | "quiet" }[]
```

Notices as a thread is woken with them, beside their cards' titles and tones.
