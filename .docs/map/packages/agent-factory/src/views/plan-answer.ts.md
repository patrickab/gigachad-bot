# `packages/agent-factory/src/views/plan-answer.ts`

Builds the answer to "show me this plan": where it stands, its waves, tasks and what each specification cost.

A plan is a set of waves that lands on the target branch together. This computes its current state from the waves' own logs, and shares the wording of the stage and the specification rules with the plan report and the brainstorm answer so they agree.

Consumes:
- The plan's recorded state and its brainstorm specifications
- The plan's standing (waiting, running, stuck and why) as the plan domain judges it; no second rule here
- The waves' folded logs and a fresh look at each wave, final ones too; a wave's kept run record, once it has one, is used for its cost instead of the look's runs
- The registered repositories, whose brainstorms are searched for a plan without a store
- The goals around a wave as `plan/graph.ts` reads them, and the wave's direct upstreams as `wave/wave-links.ts` names them

Provides:
- The answer of `plans.get`
- The plan as one markdown document, for `plans.get` with `full` and the architect's brief
- One wording of a plan's stage (open, landed, landing failed) for the answer, the report and the run's report file
- One wording of a plan's standing for the cards of `plans.get` and `waves.list`
- A `not_found` error, also for `plans.report`: what an approved plan that has not started waits for, else the expected plan store form
- The index of the waves around one wave for its orchestrator's brief: a line per goal or wave with its state and contract names, grouped by relation; null for a store of no plan or without a brainstorm

Invariants:
- A wave serves only specifications the plan still has: an id removed from the brainstorm is dropped

Facts:
- The open waves are listed once for all the looks of a plan's waves, and not at all for a plan without waves; an unreadable open wave fails the answer
- The stage is this store's alone, the standing covers the plan's stores in every repository, so the two can differ
- A plan without a store is found by its name alone, so one name approved in two brainstorms is reported for both
- A wave's cost counts whole in every specification it serves, so specification costs need not add up to the plan's total
- Runs whose numbers are not known are listed in `unknown` instead of being counted silently
- The index leaves out the wave itself, its own goals and cancelled waves without a goal, which the plan's read still lists
- For a wave without a goal, the index's upstream goals are those served by the waves in its `after`, followed through further waves without goals, and what those goals wait for
- A wave without a goal is listed with its memory store, since `graph.goal` reads contracts of goals only

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](../plan/graph.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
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
| [`planAnswer`](#interface-planAnswer) | function | ×2 | ×2 | The plan's standing, its specifications with their state and every wave of the plan with its tasks, computed from the… | `packages/agent-factory/src/views/plan-answer.ts:89-108` |
| [`planMarkdown`](#interface-planMarkdown) | function | ×2 | ×2 | The plan as one markdown document: per specification what was asked, then where it stands. | `packages/agent-factory/src/views/plan-answer.ts:119-130` |
| [`planStageFields`](#interface-planStageFields) | function | ×2 | ×2 |  | `packages/agent-factory/src/views/plan-answer.ts:59-61` |
| [`planStageText`](#interface-planStageText) | function | ×2 | ×3 | The plan's stage in one line, alike in `plans.get`, `plans.report` and `run/report.md`. | `packages/agent-factory/src/views/plan-answer.ts:64-68` |
| [`servedSpecifications`](#interface-servedSpecifications) | function | ×2 | ×2 | The ids of `served` that are specifications of the plan: an id removed from the brainstorm since serves none. | `packages/agent-factory/src/views/plan-answer.ts:71-74` |
| [`specificationState`](#interface-specificationState) | function | ×2 | ×2 | A wave counts whole in every specification it serves, so their costs need not add up to the plan's total. | `packages/agent-factory/src/views/plan-answer.ts:77-80` |
| [`standingText`](#interface-standingText) | function | ×2 | ×2 | A plan's state and its reason in one line, alike in the cards of `plans.get` and `waves.list`. | `packages/agent-factory/src/views/plan-answer.ts:23-25` |
| [`planWaves`](#interface-planWaves) | function | ×1 | ×1 | The plan of the store `store` and its waves, oldest first; `not_found` when the store is no plan, saying what an… | `packages/agent-factory/src/views/plan-answer.ts:47-57` |
| [`surroundingsText`](#interface-surroundingsText) | function | ×1 | ×1 | The waves of the plan of `fold` and those linked to it through the chain, a line each, grouped by their relation to it;… | `packages/agent-factory/src/views/plan-answer.ts:159-189` |

<a id="interface-planAnswer"></a>

**`planAnswer`** · `packages/agent-factory/src/views/plan-answer.ts:89-108` · function · ×2 files · ×2 uses

```ts
export async function planAnswer(store: string): Promise<PlanAnswer>
```

The plan's standing, its specifications with their state and every wave of the plan with its tasks, computed from the waves' logs.

<a id="interface-planMarkdown"></a>

**`planMarkdown`** · `packages/agent-factory/src/views/plan-answer.ts:119-130` · function · ×2 files · ×2 uses

```ts
export function planMarkdown(state: PlanAnswer): string
```

The plan as one markdown document: per specification what was asked, then where it stands.

<a id="interface-planStageFields"></a>

**`planStageFields`** · `packages/agent-factory/src/views/plan-answer.ts:59-61` · function · ×2 files · ×2 uses

```ts
export function planStageFields({ stage, landed, landingFailure, minorsWaves }: PlanState): PlanStageFields
```

<a id="interface-planStageText"></a>

**`planStageText`** · `packages/agent-factory/src/views/plan-answer.ts:64-68` · function · ×2 files · ×3 uses

```ts
export function planStageText({ stage, landed, landingFailure }: PlanStageFields): string
```

The plan's stage in one line, alike in `plans.get`, `plans.report` and `run/report.md`.

<a id="interface-servedSpecifications"></a>

**`servedSpecifications`** · `packages/agent-factory/src/views/plan-answer.ts:71-74` · function · ×2 files · ×2 uses

```ts
export function servedSpecifications(served: string[] | undefined, specifications: readonly { id: string }[]): string[]
```

The ids of `served` that are specifications of the plan: an id removed from the brainstorm since serves none.

<a id="interface-specificationState"></a>

**`specificationState`** · `packages/agent-factory/src/views/plan-answer.ts:77-80` · function · ×2 files · ×2 uses

```ts
export function specificationState(specification: PlanSpecification, waves: readonly { tag: string; cost: number | null; specifications: string[] }[]): SpecificationState
```

A wave counts whole in every specification it serves, so their costs need not add up to the plan's total.

<a id="interface-standingText"></a>

**`standingText`** · `packages/agent-factory/src/views/plan-answer.ts:23-25` · function · ×2 files · ×2 uses

```ts
export function standingText({ state, why }: Pick<WorkNode, "state" | "why">): string
```

A plan's state and its reason in one line, alike in the cards of `plans.get` and `waves.list`.

<a id="interface-planWaves"></a>

**`planWaves`** · `packages/agent-factory/src/views/plan-answer.ts:47-57` · function · ×1 files · ×1 uses

```ts
export async function planWaves(action: string, store: string): Promise<{ plan: PlanState; waves: WaveFile[] }>
```

The plan of the store `store` and its waves, oldest first; `not_found` when the store is no plan, saying what an approved one waits for.

<a id="interface-surroundingsText"></a>

**`surroundingsText`** · `packages/agent-factory/src/views/plan-answer.ts:159-189` · function · ×1 files · ×1 uses

```ts
export async function surroundingsText(fold: WaveFold & { plan: string }): Promise<string | null>
```

The waves of the plan of `fold` and those linked to it through the chain, a line each, grouped by their relation to it;
its own goals, cancelled waves without a goal and all texts are left out. Null for a store of no plan.
