# `packages/agent-factory/src/views/plan-answer.ts`

Builds the answer to "show me this plan": where it stands, its waves, tasks and what each specification cost.

A plan is a set of waves that lands on the target branch together. This computes its current state from the waves' own logs, and shares the wording of the stage and the specification rules with the plan report and the brainstorm answer so they agree.

Consumes:
- The plan's recorded state and its brainstorm specifications
- The plan's standing (waiting, running, stuck and why) as the plan domain judges it; no second rule here
- The waves' folded logs and a fresh look at each wave, final ones too; a wave's kept run record, once it has one, is used for its cost instead of the look's runs
- The registered repositories, whose brainstorms are searched for a plan without a store

Provides:
- The answer of `plans.get`
- The plan as one markdown document, for `plans.get` with `full` and the briefs of orchestrator and architect; `planDocument` answers null where a record is not found
- One wording of a plan's stage (open, landed, landing failed) for the answer, the report and the run's report file
- One wording of a plan's standing for the cards of `plans.get` and `waves.list`
- A `not_found` error, also for `plans.report`: what an approved plan that has not started waits for, else the expected plan store form

Invariants:
- A wave serves only specifications the plan still has: an id removed from the brainstorm is dropped

Facts:
- The open waves are listed once for all the looks of a plan's waves, and not at all for a plan without waves; an unreadable open wave fails the answer
- The stage is this store's alone, the standing covers the plan's stores in every repository, so the two can differ
- A plan without a store is found by its name alone, so one name approved in two brainstorms is reported for both
- A wave's cost counts whole in every specification it serves, so specification costs need not add up to the plan's total
- Runs whose numbers are not known are listed in `unknown` instead of being counted silently

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](../plan/architect-runner.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](view-fixtures.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`planAnswer`](#interface-planAnswer) | function | ×2 | ×2 | The plan's standing, its specifications with their state and every wave of the plan with its tasks, computed from the… | `packages/agent-factory/src/views/plan-answer.ts:85-104` |
| [`planMarkdown`](#interface-planMarkdown) | function | ×2 | ×2 | The plan as one markdown document: per specification what was asked, then where it stands. | `packages/agent-factory/src/views/plan-answer.ts:115-126` |
| [`planStageFields`](#interface-planStageFields) | function | ×2 | ×2 |  | `packages/agent-factory/src/views/plan-answer.ts:55-57` |
| [`planStageText`](#interface-planStageText) | function | ×2 | ×3 | The plan's stage in one line, alike in `plans.get`, `plans.report` and `run/report.md`. | `packages/agent-factory/src/views/plan-answer.ts:60-64` |
| [`servedSpecifications`](#interface-servedSpecifications) | function | ×2 | ×2 | The ids of `served` that are specifications of the plan: an id removed from the brainstorm since serves none. | `packages/agent-factory/src/views/plan-answer.ts:67-70` |
| [`specificationState`](#interface-specificationState) | function | ×2 | ×2 | A wave counts whole in every specification it serves, so their costs need not add up to the plan's total. | `packages/agent-factory/src/views/plan-answer.ts:73-76` |
| [`standingText`](#interface-standingText) | function | ×2 | ×2 | A plan's state and its reason in one line, alike in the cards of `plans.get` and `waves.list`. | `packages/agent-factory/src/views/plan-answer.ts:19-21` |
| [`planDocument`](#interface-planDocument) | function | ×1 | ×1 | The document of the plan of the store `store`; null for a store without a plan record. | `packages/agent-factory/src/views/plan-answer.ts:129-136` |
| [`planWaves`](#interface-planWaves) | function | ×1 | ×1 | The plan of the store `store` and its waves, oldest first; `not_found` when the store is no plan, saying what an… | `packages/agent-factory/src/views/plan-answer.ts:43-53` |

<a id="interface-planAnswer"></a>

**`planAnswer`** · `packages/agent-factory/src/views/plan-answer.ts:85-104` · function · ×2 files · ×2 uses

```ts
export async function planAnswer(store: string): Promise<PlanAnswer>
```

The plan's standing, its specifications with their state and every wave of the plan with its tasks, computed from the waves' logs.

<a id="interface-planMarkdown"></a>

**`planMarkdown`** · `packages/agent-factory/src/views/plan-answer.ts:115-126` · function · ×2 files · ×2 uses

```ts
export function planMarkdown(state: PlanAnswer): string
```

The plan as one markdown document: per specification what was asked, then where it stands.

<a id="interface-planStageFields"></a>

**`planStageFields`** · `packages/agent-factory/src/views/plan-answer.ts:55-57` · function · ×2 files · ×2 uses

```ts
export function planStageFields({ stage, landed, landingFailure, minorsWaves }: PlanState): PlanStageFields
```

<a id="interface-planStageText"></a>

**`planStageText`** · `packages/agent-factory/src/views/plan-answer.ts:60-64` · function · ×2 files · ×3 uses

```ts
export function planStageText({ stage, landed, landingFailure }: PlanStageFields): string
```

The plan's stage in one line, alike in `plans.get`, `plans.report` and `run/report.md`.

<a id="interface-servedSpecifications"></a>

**`servedSpecifications`** · `packages/agent-factory/src/views/plan-answer.ts:67-70` · function · ×2 files · ×2 uses

```ts
export function servedSpecifications(served: string[] | undefined, specifications: readonly { id: string }[]): string[]
```

The ids of `served` that are specifications of the plan: an id removed from the brainstorm since serves none.

<a id="interface-specificationState"></a>

**`specificationState`** · `packages/agent-factory/src/views/plan-answer.ts:73-76` · function · ×2 files · ×2 uses

```ts
export function specificationState(specification: PlanSpecification, waves: readonly { tag: string; cost: number | null; specifications: string[] }[]): SpecificationState
```

A wave counts whole in every specification it serves, so their costs need not add up to the plan's total.

<a id="interface-standingText"></a>

**`standingText`** · `packages/agent-factory/src/views/plan-answer.ts:19-21` · function · ×2 files · ×2 uses

```ts
export function standingText({ state, why }: Pick<WorkNode, "state" | "why">): string
```

A plan's state and its reason in one line, alike in the cards of `plans.get` and `waves.list`.

<a id="interface-planDocument"></a>

**`planDocument`** · `packages/agent-factory/src/views/plan-answer.ts:129-136` · function · ×1 files · ×1 uses

```ts
export async function planDocument(store: string): Promise<string | null>
```

The document of the plan of the store `store`; null for a store without a plan record.

<a id="interface-planWaves"></a>

**`planWaves`** · `packages/agent-factory/src/views/plan-answer.ts:43-53` · function · ×1 files · ×1 uses

```ts
export async function planWaves(action: string, store: string): Promise<{ plan: PlanState; waves: WaveFile[] }>
```

The plan of the store `store` and its waves, oldest first; `not_found` when the store is no plan, saying what an approved one waits for.
