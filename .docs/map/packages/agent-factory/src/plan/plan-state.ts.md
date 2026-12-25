# `packages/agent-factory/src/plan/plan-state.ts`

Records what happened to a plan (declared, landed, failed to land) and answers its current state.

This log is a plan's identity: its repository, central branch, worktree, target and brainstorm are read from here by everything that works on plans. A store without this log is no plan. Beside it lies the intent of a landing in progress, from which a landing whose process died is finished.

Consumes:
- memory-store's log with a kept fold: the state computed from all events and stored beside them

Provides:
- The current state of a plan store, null when the store is no plan
- An append that can decide on the current state under the log's lock
- The stored intent of a landing: its commit, when it read its waves and which it covers first

Invariants:
- The first event of a log is `declared`; any other is an error
- The fold's version must change whenever the event handling or the state's shape does, or old states are read as current
- No new event kind: the fold of an older release has no case for it and would lose the plan, so the intent is a file

State:
- `run/plan.jsonl` with the events and `run/plan.fold` with the computed state, in the plan's store
- `run/landing.json`, there only while a landing is under way or was interrupted

Facts:
- The log's existence is checked before reading, because reading the fold takes a lock that would write a file into a store that is no plan
- The stage stays landed when a wave is declared afterwards: whether the plan counts as landed is judged against its waves in `plan-store.ts`
- A landing clears an earlier landing failure; a failed landing keeps an earlier landing's record
- An intent alone does not say that the target moved: that is judged from the branch, in `plan-store.ts`
- A `landed` event of an older release lacks the time its waves were read

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/waves-list-sample.ts`](../../scripts/waves-list-sample.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](architect-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](feedback.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](sync-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readPlanState`](#interface-readPlanState) | function | ×16 | ×29 | The kept fold of `store`; null when the store is no plan. | `packages/agent-factory/src/plan/plan-state.ts:60-64` |
| [`appendPlanEvent`](#interface-appendPlanEvent) | function | ×2 | ×6 | Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the current… | `packages/agent-factory/src/plan/plan-state.ts:70-82` |
| [`runDir`](#interface-runDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/plan-state.ts:27` |
| [`NewPlanEvent`](#interface-NewPlanEvent) | type | ×0 | ×0 | A plan event as its writer gives it: `at` is stamped at the append. | `packages/agent-factory/src/plan/plan-state.ts:23` |
| [`PlanEvent`](#interface-PlanEvent) | type | ×0 | ×0 |  | `packages/agent-factory/src/plan/plan-state.ts:15-20` |

<a id="interface-readPlanState"></a>

**`readPlanState`** · `packages/agent-factory/src/plan/plan-state.ts:60-64` · function · ×16 files · ×29 uses

```ts
export async function readPlanState(store: string): Promise<PlanState | null>
```

The kept fold of `store`; null when the store is no plan.

<a id="interface-appendPlanEvent"></a>

**`appendPlanEvent`** · `packages/agent-factory/src/plan/plan-state.ts:70-82` · function · ×2 files · ×6 uses

```ts
export async function appendPlanEvent(store: string, event: NewPlanEvent | ((state: PlanState | null) => Promise<NewPlanEvent | null>)): Promise<PlanState | null>
```

Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the
current state (a compare-and-append): null appends nothing. Answers the state after it.

<a id="interface-runDir"></a>

**`runDir`** · `packages/agent-factory/src/plan/plan-state.ts:27` · constant · ×1 files · ×1 uses

```ts
export const runDir
```

<a id="interface-NewPlanEvent"></a>

**`NewPlanEvent`** · `packages/agent-factory/src/plan/plan-state.ts:23` · type · ×0 files · ×0 uses

```ts
export type NewPlanEvent
```

A plan event as its writer gives it: `at` is stamped at the append.

<a id="interface-PlanEvent"></a>

**`PlanEvent`** · `packages/agent-factory/src/plan/plan-state.ts:15-20` · type · ×0 files · ×0 uses

```ts
export type PlanEvent
```
