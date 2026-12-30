# `packages/agent-factory/src/plan/plan-state.ts`

Records what happened to a plan (declared, landed, failed to land) and answers its current state.

This log is a plan's identity: its repository, central branch, worktree, target and brainstorm are read from here by everything that works on plans. A store without this log is no plan. Beside it lies the intent of a landing in progress, from which a landing whose process died is finished.

Consumes:
- memory-store's log with a kept fold: the state computed from all events and stored beside them

Provides:
- The current state of a plan store, null when the store is no plan
- An append that can decide on the current state under the log's lock
- The stored intent of a landing: its commit, when it read its waves, which it covers first and which goal commit holds which waves
- The one rule which waves a plan's last landing covers: those declared until it read the plan's waves

Invariants:
- The first event of a log is `declared`; any other is an error
- The fold's version must change whenever the event handling or the state's shape does, or old states are read as current
- No new event kind: the fold of an older release has no case for it and would lose the plan, so the intent is a file

State:
- `run/plan.jsonl` with the events and `run/plan.fold` with the computed state, in the plan's store
- `run/landing.json`, there only while a landing is under way or was interrupted

Facts:
- An intent of an earlier release has no goal commits
- The log's existence is checked before reading, because reading the fold takes a lock that would write a file into a store that is no plan
- The stage stays landed when a wave is declared afterwards: whether the plan counts as landed is judged against its waves in `plan-store.ts`
- A landing clears an earlier landing failure; a failed landing keeps an earlier landing's record
- An intent alone does not say that the target moved: that is judged from the branch, in `plan-store.ts`
- A `landed` event of an older release lacks the time its waves were read
- A `landed` event marked `foundOnTarget` records a commit the target held already: no landing of the plan ran gates on it

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`factory/preview_sample_plan.ts`](../../../../factory/preview_sample_plan.ts.md)
- [`packages/agent-factory/src/actions/calling-agent.ts`](../actions/calling-agent.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](architect-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](architecture-result.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](link-changes.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](message-kinds.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/plan-test-kit.ts`](plan-test-kit.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](report-finding.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](sync-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readPlanState`](#interface-readPlanState) | function | ×24 | ×54 | The kept fold of `store`; null when the store is no plan. | `packages/agent-factory/src/plan/plan-state.ts:65-69` |
| [`appendPlanEvent`](#interface-appendPlanEvent) | function | ×4 | ×8 | Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the current… | `packages/agent-factory/src/plan/plan-state.ts:75-87` |
| [`lastLandingCovers`](#interface-lastLandingCovers) | function | ×3 | ×3 | Whether the plan's last landing covers a wave declared at `declaredAt`: it waits for all of the plan's waves to be… | `packages/agent-factory/src/plan/plan-state.ts:90-92` |
| [`LandingIntent`](#interface-LandingIntent) | interface | ×2 | ×7 | What finishing a landing needs once the target moved, for a call after the landing's process died. | `packages/agent-factory/src/plan/plan-state.ts:95-110` |
| [`clearLandingIntent`](#interface-clearLandingIntent) | function | ×1 | ×2 |  | `packages/agent-factory/src/plan/plan-state.ts:121-123` |
| [`readLandingIntent`](#interface-readLandingIntent) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/plan-state.ts:116-119` |
| [`runDir`](#interface-runDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/plan-state.ts:29` |
| [`writeLandingIntent`](#interface-writeLandingIntent) | function | ×1 | ×2 |  | `packages/agent-factory/src/plan/plan-state.ts:112-114` |
| [`NewPlanEvent`](#interface-NewPlanEvent) | type | ×0 | ×0 | A plan event as its writer gives it: `at` is stamped at the append. | `packages/agent-factory/src/plan/plan-state.ts:25` |
| [`PlanEvent`](#interface-PlanEvent) | type | ×0 | ×0 |  | `packages/agent-factory/src/plan/plan-state.ts:17-22` |

<a id="interface-readPlanState"></a>

**`readPlanState`** · `packages/agent-factory/src/plan/plan-state.ts:65-69` · function · ×24 files · ×54 uses

```ts
export async function readPlanState(store: string): Promise<PlanState | null>
```

The kept fold of `store`; null when the store is no plan.

<a id="interface-appendPlanEvent"></a>

**`appendPlanEvent`** · `packages/agent-factory/src/plan/plan-state.ts:75-87` · function · ×4 files · ×8 uses

```ts
export async function appendPlanEvent(store: string, event: NewPlanEvent | ((state: PlanState | null) => Promise<NewPlanEvent | null>)): Promise<PlanState | null>
```

Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the
current state (a compare-and-append): null appends nothing. Answers the state after it.

<a id="interface-lastLandingCovers"></a>

**`lastLandingCovers`** · `packages/agent-factory/src/plan/plan-state.ts:90-92` · function · ×3 files · ×3 uses

```ts
export function lastLandingCovers({ landed }: Pick<PlanState, "landed">, declaredAt: string): boolean
```

Whether the plan's last landing covers a wave declared at `declaredAt`: it waits for all of the plan's waves to be final, so it covers each declared until it read them.

<a id="interface-LandingIntent"></a>

**`LandingIntent`** · `packages/agent-factory/src/plan/plan-state.ts:95-110` · interface · ×2 files · ×7 uses

```ts
export interface LandingIntent
```

What finishing a landing needs once the target moved, for a call after the landing's process died.

<a id="interface-clearLandingIntent"></a>

**`clearLandingIntent`** · `packages/agent-factory/src/plan/plan-state.ts:121-123` · function · ×1 files · ×2 uses

```ts
export async function clearLandingIntent(store: string): Promise<void>
```

<a id="interface-readLandingIntent"></a>

**`readLandingIntent`** · `packages/agent-factory/src/plan/plan-state.ts:116-119` · function · ×1 files · ×1 uses

```ts
export async function readLandingIntent(store: string): Promise<LandingIntent | null>
```

<a id="interface-runDir"></a>

**`runDir`** · `packages/agent-factory/src/plan/plan-state.ts:29` · constant · ×1 files · ×1 uses

```ts
export const runDir
```

<a id="interface-writeLandingIntent"></a>

**`writeLandingIntent`** · `packages/agent-factory/src/plan/plan-state.ts:112-114` · function · ×1 files · ×2 uses

```ts
export async function writeLandingIntent(store: string, intent: LandingIntent): Promise<void>
```

<a id="interface-NewPlanEvent"></a>

**`NewPlanEvent`** · `packages/agent-factory/src/plan/plan-state.ts:25` · type · ×0 files · ×0 uses

```ts
export type NewPlanEvent
```

A plan event as its writer gives it: `at` is stamped at the append.

<a id="interface-PlanEvent"></a>

**`PlanEvent`** · `packages/agent-factory/src/plan/plan-state.ts:17-22` · type · ×0 files · ×0 uses

```ts
export type PlanEvent
```
