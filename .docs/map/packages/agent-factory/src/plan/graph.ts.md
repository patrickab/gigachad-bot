# `packages/agent-factory/src/plan/graph.ts`

Reads the goals of a repository's plans with their links, current waves and contracts, without changing anything.

A brainstorm holds the plans of a repository and their goals. This file joins each goal with the wave that currently builds it, for the graph action and for the agents that need to know what surrounds a wave.

Consumes:
- Specification and plan records of the brainstorm and the waves of the plan stores
- Landed and cancelled state and recorded repositories from `plan-standing.ts`
- Goal links, the choice of a goal's current wave and the contracts of waves

Provides:
- The open plans (not landed, cancelled or parked; drafts included) with a revision that `graph.apply` takes back
- One goal in full, also of a landed or parked plan, and the goals and goal-less waves around a wave
- The contracts of goals that may be lost by a move

Invariants:
- The revision is the last seqs of the specification and plan logs, read before the records, so a change during the read makes a batch built on it stale
- A goal's current wave is chosen among the waves of its plan's store in its own repository; an unreadable wave must throw and never read as no wave

Facts:
- The graph of open plans leaves out links to goals of landed plans; the single-goal view keeps them
- A goal's contracts are those its wave lists plus the wave's own; without a wave, those of its store that no wave of the store lists or owns
- Only contracts that can be read are listed
- A goal counts as started when its current wave has started and is not cancelled

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-graph.ts`](../actions/actions-graph.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](architect-runner.ts.md)
- [`packages/agent-factory/src/plan/graph-apply.ts`](graph-apply.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](planner.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readGraph`](#interface-readGraph) | function | ×4 | ×5 |  | `packages/agent-factory/src/plan/graph.ts:159-180` |
| [`GraphAnswer`](#interface-GraphAnswer) | type | ×2 | ×5 |  | `packages/agent-factory/src/plan/graph.ts:28-33` |
| [`GraphGoal`](#interface-GraphGoal) | type | ×2 | ×5 |  | `packages/agent-factory/src/plan/graph.ts:43-55` |
| [`ContractName`](#interface-ContractName) | type | ×1 | ×2 |  | `packages/agent-factory/src/plan/graph.ts:57` |
| [`GoalDetails`](#interface-GoalDetails) | type | ×1 | ×4 | One goal in full: also of a landed, parked or cancelled plan. | `packages/agent-factory/src/plan/graph.ts:60-75` |
| [`GraphPlan`](#interface-GraphPlan) | type | ×1 | ×2 |  | `packages/agent-factory/src/plan/graph.ts:35-41` |
| [`RelatedGoal`](#interface-RelatedGoal) | type | ×1 | ×4 |  | `packages/agent-factory/src/plan/graph.ts:77-80` |
| [`Surroundings`](#interface-Surroundings) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/graph.ts:82-86` |
| [`readGoal`](#interface-readGoal) | function | ×1 | ×1 | `not_found` for an id of no live specification. | `packages/agent-factory/src/plan/graph.ts:227-232` |
| [`readGoalContracts`](#interface-readGoalContracts) | function | ×1 | ×2 | The contracts of each of `goalIds` that is a live specification, by goal id. | `packages/agent-factory/src/plan/graph.ts:202-207` |
| [`readSurroundings`](#interface-readSurroundings) | function | ×1 | ×1 | What surrounds a wave of the plan store `store` that serves `goalIds` (empty: a wave without goals). `neededGoalIds`:… | `packages/agent-factory/src/plan/graph.ts:248-270` |
| [`revisionSeqs`](#interface-revisionSeqs) | function | ×1 | ×4 | The last seqs a revision stands for; throws `invalid` for an unknown one. | `packages/agent-factory/src/plan/graph.ts:97-101` |
| [`revisionOf`](#interface-revisionOf) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/graph.ts:92-94` |

<a id="interface-readGraph"></a>

**`readGraph`** · `packages/agent-factory/src/plan/graph.ts:159-180` · function · ×4 files · ×5 uses

```ts
export async function readGraph(brainstorm: Brainstorm): Promise<GraphAnswer>
```

<a id="interface-GraphAnswer"></a>

**`GraphAnswer`** · `packages/agent-factory/src/plan/graph.ts:28-33` · type · ×2 files · ×5 uses

```ts
export type GraphAnswer
```

<a id="interface-GraphGoal"></a>

**`GraphGoal`** · `packages/agent-factory/src/plan/graph.ts:43-55` · type · ×2 files · ×5 uses

```ts
export type GraphGoal
```

<a id="interface-ContractName"></a>

**`ContractName`** · `packages/agent-factory/src/plan/graph.ts:57` · type · ×1 files · ×2 uses

```ts
export type ContractName
```

<a id="interface-GoalDetails"></a>

**`GoalDetails`** · `packages/agent-factory/src/plan/graph.ts:60-75` · type · ×1 files · ×4 uses

```ts
export type GoalDetails
```

One goal in full: also of a landed, parked or cancelled plan.

<a id="interface-GraphPlan"></a>

**`GraphPlan`** · `packages/agent-factory/src/plan/graph.ts:35-41` · type · ×1 files · ×2 uses

```ts
export type GraphPlan
```

<a id="interface-RelatedGoal"></a>

**`RelatedGoal`** · `packages/agent-factory/src/plan/graph.ts:77-80` · type · ×1 files · ×4 uses

```ts
export type RelatedGoal
```

<a id="interface-Surroundings"></a>

**`Surroundings`** · `packages/agent-factory/src/plan/graph.ts:82-86` · type · ×1 files · ×1 uses

```ts
export type Surroundings
```

<a id="interface-readGoal"></a>

**`readGoal`** · `packages/agent-factory/src/plan/graph.ts:227-232` · function · ×1 files · ×1 uses

```ts
export async function readGoal(brainstorm: Brainstorm, goalId: string): Promise<GoalDetails>
```

`not_found` for an id of no live specification.

<a id="interface-readGoalContracts"></a>

**`readGoalContracts`** · `packages/agent-factory/src/plan/graph.ts:202-207` · function · ×1 files · ×2 uses

```ts
export async function readGoalContracts(brainstorm: Brainstorm, goalIds: readonly string[]): Promise<Map<string, ContractName[]>>
```

The contracts of each of `goalIds` that is a live specification, by goal id.

<a id="interface-readSurroundings"></a>

**`readSurroundings`** · `packages/agent-factory/src/plan/graph.ts:248-270` · function · ×1 files · ×1 uses

```ts
export async function readSurroundings(brainstorm: Brainstorm, store: string, goalIds: readonly string[], neededGoalIds: readonly string[] = []): Promise<Surroundings>
```

What surrounds a wave of the plan store `store` that serves `goalIds` (empty: a wave without goals).
`neededGoalIds`: the goals a wave without goals comes after; they and what they wait for are upstream.

<a id="interface-revisionSeqs"></a>

**`revisionSeqs`** · `packages/agent-factory/src/plan/graph.ts:97-101` · function · ×1 files · ×4 uses

```ts
export function revisionSeqs(revision: string): RevisionSeqs
```

The last seqs a revision stands for; throws `invalid` for an unknown one.

<a id="interface-revisionOf"></a>

**`revisionOf`** · `packages/agent-factory/src/plan/graph.ts:92-94` · function · ×0 files · ×0 uses

```ts
export function revisionOf({ specification, plan }: RevisionSeqs): string
```
