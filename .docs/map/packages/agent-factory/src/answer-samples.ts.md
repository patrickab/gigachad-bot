# `packages/agent-factory/src/answer-samples.ts`

Generated sample answers of the factory's published read actions and sample notices, for readers of the factory.

Holds one made-up answer for each of ten published actions and a second, slim one of the brainstorm, on waves, brainstorm, plan, insights, workspaces, the exported figures and the exported reviews; the other published answers, such as those on tasks, the release and `map.agentView`, have none here. It also holds notices (the messages a thread is woken with) in the factory's current wording, for readers that parse their text. Because every sample answer is typed with the published answer types, the package's type check fails when a sample no longer satisfies the contract; a new optional field goes unnoticed.

Consumes:
- The published answer types in `answers.ts`, which each sample answer must satisfy
- The sample data and notice samples in `view-fixtures.ts`, from which `bun scripts/answer-samples.ts` generates this file

Provides:
- A realistic answer for each of these actions, keyed by the action's name, the slim brainstorm as `brainstorm.get slim`; optional fields can be missing
- Sample notices, each with the text a thread is woken with and its card's title and tone

Invariants:
- Never edited by hand: change the fixtures and run `bun scripts/answer-samples.ts` again
- Imports only `answers.ts`; `answers.test.ts` holds it to that closed set

Facts:
- Thousands of lines of literal data: read the answer types for the contract, and this file only for an example value
- The samples are not one consistent snapshot: the same workspace is `open` in the list and `conflict` in the single answer
- The `figures.export`, `reviews.findings` and `reviews.texts` samples are also committed as JSON files beside it, written by the same script, for readers outside TypeScript
- `answers.test.ts` fails when the notices differ from what the notice builders word now

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ANSWER_SAMPLES`](#interface-ANSWER_SAMPLES) | constant | ×0 | ×0 |  | `packages/agent-factory/src/answer-samples.ts:9-5876` |
| [`NOTICE_SAMPLES`](#interface-NOTICE_SAMPLES) | constant | ×0 | ×0 | Notices as a thread is woken with them, beside their cards' titles and tones. | `packages/agent-factory/src/answer-samples.ts:5879-5985` |

<a id="interface-ANSWER_SAMPLES"></a>

**`ANSWER_SAMPLES`** · `packages/agent-factory/src/answer-samples.ts:9-5876` · constant · ×0 files · ×0 uses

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

**`NOTICE_SAMPLES`** · `packages/agent-factory/src/answer-samples.ts:5879-5985` · constant · ×0 files · ×0 uses

```ts
export const NOTICE_SAMPLES: { brief: string; title: string; tone: "attention" | "quiet" }[]
```

Notices as a thread is woken with them, beside their cards' titles and tones.
