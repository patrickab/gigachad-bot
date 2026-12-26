# `packages/agent-factory/src/plan/feedback.ts`

Defines the old `feedback` tool of factory agents and the shape in which a piece of feedback becomes a finding.

Agents report what cost them time or context as findings now. The old tool stays defined for agents that are already running, and the one-time import of old brainstorm feedback records uses the same finding shape as its calls.

Consumes:
- The plan store's state and the plan record of the same name in its brainstorm

Provides:
- The specification of the old `feedback` tool
- A friction finding of impact medium, without evidence: the title is the first line of what happened, the problem keeps the whole text with cost and suggestion
- The lookup from a plan store to its plan record, null when there is none, which plan points and finding reports use

Facts:
- The finding has no evidence, so `importFindings` stores it and `reportFinding` would refuse it
- A missing plan record reads as no plan, while any other failure is thrown

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/import-feedback.ts`](../../scripts/import-feedback.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](plan-points.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](report-finding.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FeedbackParams`](#interface-FeedbackParams) | type | ×2 | ×2 |  | `packages/agent-factory/src/plan/feedback.ts:26` |
| [`feedbackFinding`](#interface-feedbackFinding) | function | ×2 | ×2 | The finding a piece of feedback is stored as. It has no evidence, so only `importFindings` takes it. | `packages/agent-factory/src/plan/feedback.ts:38-44` |
| [`storePlanRecord`](#interface-storePlanRecord) | function | ×2 | ×2 | The plan record of the plan store `plan` and its brainstorm; null when the store is no plan. | `packages/agent-factory/src/plan/feedback.ts:47-56` |
| [`FEEDBACK_SPEC`](#interface-FEEDBACK_SPEC) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/feedback.ts:28-35` |
| [`FEEDBACK_TOOL`](#interface-FEEDBACK_TOOL) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/feedback.ts:18` |

<a id="interface-FeedbackParams"></a>

**`FeedbackParams`** · `packages/agent-factory/src/plan/feedback.ts:26` · type · ×2 files · ×2 uses

```ts
export type FeedbackParams
```

<a id="interface-feedbackFinding"></a>

**`feedbackFinding`** · `packages/agent-factory/src/plan/feedback.ts:38-44` · function · ×2 files · ×2 uses

```ts
export function feedbackFinding({ what, cost, suggestion }: Pick<FeedbackParams, "what" | "cost" | "suggestion">): FindingReport
```

The finding a piece of feedback is stored as. It has no evidence, so only `importFindings` takes it.

<a id="interface-storePlanRecord"></a>

**`storePlanRecord`** · `packages/agent-factory/src/plan/feedback.ts:47-56` · function · ×2 files · ×2 uses

```ts
export async function storePlanRecord(plan: string): Promise<{ brainstorm: Brainstorm; record: Item } | null>
```

The plan record of the plan store `plan` and its brainstorm; null when the store is no plan.

<a id="interface-FEEDBACK_SPEC"></a>

**`FEEDBACK_SPEC`** · `packages/agent-factory/src/plan/feedback.ts:28-35` · constant · ×1 files · ×1 uses

```ts
export const FEEDBACK_SPEC
```

<a id="interface-FEEDBACK_TOOL"></a>

**`FEEDBACK_TOOL`** · `packages/agent-factory/src/plan/feedback.ts:18` · constant · ×1 files · ×1 uses

```ts
export const FEEDBACK_TOOL
```
