# `packages/agent-factory/src/views/plan-answer.ts`

Builds the answer to "show me this plan": where it stands, its waves, tasks and what each specification cost.

A plan is a set of waves that lands on the target branch together. This computes its current state from the waves' own logs, and shares the wording of the stage and the specification rules with the plan report and the brainstorm answer so they agree.

Consumes:
- The plan's recorded state and its brainstorm specifications
- The plan's standing (waiting, running, stuck and why) as the plan domain judges it; no second rule here
- The waves' folded logs; a final wave's kept run record is used for its cost instead of a fresh look
- The registered repositories, whose brainstorms are searched for a plan without a store

Provides:
- The answer of `plans.get`
- One wording of a plan's stage (open, landed, landing failed) for the answer, the report and the run's report file
- One wording of a plan's standing for the cards of `plans.get` and `waves.list`
- A `not_found` error, also for `plans.report`: what an approved plan that has not started waits for, else the expected plan store form

Invariants:
- A wave serves only specifications the plan still has: an id removed from the brainstorm is dropped

Facts:
- The stage is this store's alone, the standing covers the plan's stores in every repository, so the two can differ
- A plan without a store is found by its name alone, so one name approved in two brainstorms is reported for both
- A wave's cost counts whole in every specification it serves, so specification costs need not add up to the plan's total
- Runs whose numbers are not known are listed in `unknown` instead of being counted silently

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`planStageFields`](#interface-planStageFields) | function | ×2 | ×2 |  | `packages/agent-factory/src/views/plan-answer.ts:22-24` |
| [`planStageText`](#interface-planStageText) | function | ×2 | ×3 | The plan's stage in one line, alike in `plans.get`, `plans.report` and `run/report.md`. | `packages/agent-factory/src/views/plan-answer.ts:27-31` |
| [`servedSpecifications`](#interface-servedSpecifications) | function | ×2 | ×2 | The ids of `declared` that are specifications of the plan: an id removed from the brainstorm since serves none. | `packages/agent-factory/src/views/plan-answer.ts:34-37` |
| [`specificationState`](#interface-specificationState) | function | ×2 | ×2 | A wave counts whole in every specification it serves, so their costs need not add up to the plan's total. | `packages/agent-factory/src/views/plan-answer.ts:40-43` |
| [`planAnswer`](#interface-planAnswer) | function | ×1 | ×1 | The plan's specifications with their state and every wave of the plan with its tasks, computed from the waves' logs. | `packages/agent-factory/src/views/plan-answer.ts:46-64` |
| [`planWaves`](#interface-planWaves) | function | ×1 | ×1 | The plan of the store `store` and its waves, oldest first; `not_found` when the store is no plan. | `packages/agent-factory/src/views/plan-answer.ts:14-20` |

<a id="interface-planStageFields"></a>

**`planStageFields`** · `packages/agent-factory/src/views/plan-answer.ts:22-24` · function · ×2 files · ×2 uses

```ts
export function planStageFields({ stage, landed, landingFailure, minorsWaves }: PlanState): PlanStageFields
```

<a id="interface-planStageText"></a>

**`planStageText`** · `packages/agent-factory/src/views/plan-answer.ts:27-31` · function · ×2 files · ×3 uses

```ts
export function planStageText({ stage, landed, landingFailure }: PlanStageFields): string
```

The plan's stage in one line, alike in `plans.get`, `plans.report` and `run/report.md`.

<a id="interface-servedSpecifications"></a>

**`servedSpecifications`** · `packages/agent-factory/src/views/plan-answer.ts:34-37` · function · ×2 files · ×2 uses

```ts
export function servedSpecifications(declared: string[] | undefined, specifications: readonly { id: string }[]): string[]
```

The ids of `declared` that are specifications of the plan: an id removed from the brainstorm since serves none.

<a id="interface-specificationState"></a>

**`specificationState`** · `packages/agent-factory/src/views/plan-answer.ts:40-43` · function · ×2 files · ×2 uses

```ts
export function specificationState(specification: PlanSpecification, waves: readonly { tag: string; cost: number | null; specifications: string[] }[]): SpecificationState
```

A wave counts whole in every specification it serves, so their costs need not add up to the plan's total.

<a id="interface-planAnswer"></a>

**`planAnswer`** · `packages/agent-factory/src/views/plan-answer.ts:46-64` · function · ×1 files · ×1 uses

```ts
export async function planAnswer(store: string): Promise<PlanAnswer>
```

The plan's specifications with their state and every wave of the plan with its tasks, computed from the waves' logs.

<a id="interface-planWaves"></a>

**`planWaves`** · `packages/agent-factory/src/views/plan-answer.ts:14-20` · function · ×1 files · ×1 uses

```ts
export async function planWaves(action: string, store: string): Promise<{ plan: PlanState; waves: WaveFile[] }>
```

The plan of the store `store` and its waves, oldest first; `not_found` when the store is no plan.
