# `packages/agent-factory/src/plan/feedback.ts`

Keeps what agents report as having cost them time or context, filed under the plan they worked for.

Agents can say what slowed them down while working for the factory, through the `feedback` tool defined here. Each entry becomes a brainstorm record linked to its plan, so reports and wave answers can show it.

Consumes:
- The plan store's state and the plan record of the same name in its brainstorm
- From a tool's caller: the role and which task, wave and plan the call belongs to

Provides:
- The `feedback` tool's specification and recorder, which return at once and wake nobody
- Whether an entry was stored: false when there is no plan to keep it, which is no error
- A wave's feedback entries, oldest first
- The lookup from a plan store to its plan record, which the plan's points use as well

Invariants:
- Feedback records are only added, never edited here
- A call of a session that holds neither task nor wave is refused

Facts:
- Feedback of work without a plan is not stored: it stays only in the task's session, and in a thread's case nowhere
- A missing plan record or brainstorm store reads as no plan, while any other failure is thrown
- Empty strings stand for absent values in the log and are turned back into null when read

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/feedback-tool.ts`](../pi/feedback-tool.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](plan-points.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FEEDBACK_SPEC`](#interface-FEEDBACK_SPEC) | constant | ×2 | ×2 |  | `packages/agent-factory/src/plan/feedback.ts:34-41` |
| [`FeedbackContext`](#interface-FeedbackContext) | interface | ×2 | ×2 | Whose feedback it is: null when the session holds neither task nor wave; `task` null for a wave's own. | `packages/agent-factory/src/plan/feedback.ts:20-24` |
| [`FeedbackParams`](#interface-FeedbackParams) | type | ×2 | ×2 |  | `packages/agent-factory/src/plan/feedback.ts:32` |
| [`recordFeedback`](#interface-recordFeedback) | function | ×2 | ×3 | Stores `role`'s feedback for `whose`; `entry` is the stored entry, absent on a refusal. | `packages/agent-factory/src/plan/feedback.ts:44-58` |
| [`waveFeedback`](#interface-waveFeedback) | function | ×2 | ×3 | The entries of the wave `wave` of the plan store `plan`, oldest first; none without a plan. | `packages/agent-factory/src/plan/feedback.ts:85-99` |
| [`storePlanRecord`](#interface-storePlanRecord) | function | ×1 | ×1 | The plan record of the plan store `plan` and its brainstorm; null when the store is no plan. | `packages/agent-factory/src/plan/feedback.ts:63-72` |
| [`FEEDBACK_TOOL`](#interface-FEEDBACK_TOOL) | constant | ×0 | ×0 |  | `packages/agent-factory/src/plan/feedback.ts:17` |
| [`storeFeedback`](#interface-storeFeedback) | function | ×0 | ×0 | Adds the entry to the brainstorm of `plan`'s plan record: true when it landed, false when there is no plan to keep it. | `packages/agent-factory/src/plan/feedback.ts:75-82` |

<a id="interface-FEEDBACK_SPEC"></a>

**`FEEDBACK_SPEC`** · `packages/agent-factory/src/plan/feedback.ts:34-41` · constant · ×2 files · ×2 uses

```ts
export const FEEDBACK_SPEC
```

<a id="interface-FeedbackContext"></a>

**`FeedbackContext`** · `packages/agent-factory/src/plan/feedback.ts:20-24` · interface · ×2 files · ×2 uses

```ts
export interface FeedbackContext
```

Whose feedback it is: null when the session holds neither task nor wave; `task` null for a wave's own.

<a id="interface-FeedbackParams"></a>

**`FeedbackParams`** · `packages/agent-factory/src/plan/feedback.ts:32` · type · ×2 files · ×2 uses

```ts
export type FeedbackParams
```

<a id="interface-recordFeedback"></a>

**`recordFeedback`** · `packages/agent-factory/src/plan/feedback.ts:44-58` · function · ×2 files · ×3 uses

```ts
export async function recordFeedback(params: FeedbackParams, role: string, whose: () => Promise<FeedbackContext | null>): Promise<{ text: string; isError: boolean; entry?: FeedbackEntry }>
```

Stores `role`'s feedback for `whose`; `entry` is the stored entry, absent on a refusal.

<a id="interface-waveFeedback"></a>

**`waveFeedback`** · `packages/agent-factory/src/plan/feedback.ts:85-99` · function · ×2 files · ×3 uses

```ts
export async function waveFeedback(plan: string | null, wave: string): Promise<FeedbackEntry[]>
```

The entries of the wave `wave` of the plan store `plan`, oldest first; none without a plan.

<a id="interface-storePlanRecord"></a>

**`storePlanRecord`** · `packages/agent-factory/src/plan/feedback.ts:63-72` · function · ×1 files · ×1 uses

```ts
export async function storePlanRecord(plan: string): Promise<{ brainstorm: Brainstorm; record: Item } | null>
```

The plan record of the plan store `plan` and its brainstorm; null when the store is no plan.

<a id="interface-FEEDBACK_TOOL"></a>

**`FEEDBACK_TOOL`** · `packages/agent-factory/src/plan/feedback.ts:17` · constant · ×0 files · ×0 uses

```ts
export const FEEDBACK_TOOL
```

<a id="interface-storeFeedback"></a>

**`storeFeedback`** · `packages/agent-factory/src/plan/feedback.ts:75-82` · function · ×0 files · ×0 uses

```ts
export async function storeFeedback(plan: string | null, entry: FeedbackEntry): Promise<boolean>
```

Adds the entry to the brainstorm of `plan`'s plan record: true when it landed, false when there is no plan to keep it.
