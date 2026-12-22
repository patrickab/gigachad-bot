# `packages/agent-factory/src/plan/feedback.ts`

Feedback the agents give about the factory's work (`pi/feedback-tool.ts`): one brainstorm `feedback` record per entry,…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/feedback-tool.ts`](../pi/feedback-tool.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](plan-points.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`waveFeedback`](#interface-waveFeedback) | function | ×2 | ×3 | The entries of the wave `wave` of the plan store `plan`, oldest first; none without a plan. | `packages/agent-factory/src/plan/feedback.ts:39-53` |
| [`storeFeedback`](#interface-storeFeedback) | function | ×1 | ×1 | Adds the entry to the brainstorm of `plan`'s plan record: true when it landed, false when there is no plan to keep it. | `packages/agent-factory/src/plan/feedback.ts:29-36` |
| [`storePlanRecord`](#interface-storePlanRecord) | function | ×1 | ×1 | The plan record of the plan store `plan` and its brainstorm; null when the store is no plan. | `packages/agent-factory/src/plan/feedback.ts:17-26` |

<a id="interface-waveFeedback"></a>

**`waveFeedback`** · `packages/agent-factory/src/plan/feedback.ts:39-53` · function · ×2 files · ×3 uses

```ts
export async function waveFeedback(plan: string | null, wave: string): Promise<FeedbackEntry[]>
```

The entries of the wave `wave` of the plan store `plan`, oldest first; none without a plan.

<a id="interface-storeFeedback"></a>

**`storeFeedback`** · `packages/agent-factory/src/plan/feedback.ts:29-36` · function · ×1 files · ×1 uses

```ts
export async function storeFeedback(plan: string | null, entry: FeedbackEntry): Promise<boolean>
```

Adds the entry to the brainstorm of `plan`'s plan record: true when it landed, false when there is no plan to keep it.

<a id="interface-storePlanRecord"></a>

**`storePlanRecord`** · `packages/agent-factory/src/plan/feedback.ts:17-26` · function · ×1 files · ×1 uses

```ts
export async function storePlanRecord(plan: string): Promise<{ brainstorm: Brainstorm; record: Item } | null>
```

The plan record of the plan store `plan` and its brainstorm; null when the store is no plan.
