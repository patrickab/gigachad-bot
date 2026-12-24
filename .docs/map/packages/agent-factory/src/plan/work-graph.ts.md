# `packages/agent-factory/src/plan/work-graph.ts`

Builds the graph of a brainstorm's plans, waves and tasks: the state of each, what it waits for and its progress

People and agents following a brainstorm need one picture of all its work. This file turns records gathered elsewhere into nodes that say in one state and one sentence whether each piece goes on by itself or needs someone, and which actions the owner has on a plan.

Consumes:
- The standing of every plan record, which decides a plan's state, reason and links
- The waves in declared order with their tasks, and the stage of waves outside the plan that a wave waits for

Provides:
- All plan nodes, then the waves by plan, then the tasks by wave
- The owner's actions on a plan that has not started: approve or withdraw it, and edit its links

Invariants:
- Pure: it reads no file and no process
- Every plan record needs a standing in the input, else building the graph throws

Facts:
- A wave belongs to the first plan record that claims its store; a wave no plan claims is left out
- Links name only siblings: a dependency outside the plan or wave appears in the reason text alone
- A dependency on a wave is fulfilled once that wave's tasks are merged, which can be before the wave itself is merged
- A started wave's links stay fulfilled, also when the wave it is stacked on is blocked later
- A node waiting for a cancelled, stuck or removed one is itself stuck
- Waves and tasks offer no actions
- A done plan or wave with parts shows full progress, whatever was declared after it; a task has no progress

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workGraph`](#interface-workGraph) | function | ×2 | ×2 | Every plan, then every wave by plan, then every task by wave. | `packages/agent-factory/src/plan/work-graph.ts:159-170` |
| [`OtherWave`](#interface-OtherWave) | type | ×1 | ×1 | What is known of a wave outside the plan of the wave that names it. | `packages/agent-factory/src/plan/work-graph.ts:21` |
| [`WorkWaveInput`](#interface-WorkWaveInput) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/work-graph.ts:19` |
| [`WorkGraphInput`](#interface-WorkGraphInput) | type | ×0 | ×0 | `standings`: of every plan record (`planStandings`). `waves`: in declared order. `otherWaves`: the waves read by id,… | `packages/agent-factory/src/plan/work-graph.ts:26` |
| [`WorkTaskInput`](#interface-WorkTaskInput) | type | ×0 | ×0 | `failure`: why the task is blocked (`TaskView.failure`), null when unknown. | `packages/agent-factory/src/plan/work-graph.ts:17` |

<a id="interface-workGraph"></a>

**`workGraph`** · `packages/agent-factory/src/plan/work-graph.ts:159-170` · function · ×2 files · ×2 uses

```ts
export function workGraph(input: WorkGraphInput): WorkGraph
```

Every plan, then every wave by plan, then every task by wave.

<a id="interface-OtherWave"></a>

**`OtherWave`** · `packages/agent-factory/src/plan/work-graph.ts:21` · type · ×1 files · ×1 uses

```ts
export type OtherWave
```

What is known of a wave outside the plan of the wave that names it.

<a id="interface-WorkWaveInput"></a>

**`WorkWaveInput`** · `packages/agent-factory/src/plan/work-graph.ts:19` · type · ×1 files · ×1 uses

```ts
export type WorkWaveInput
```

<a id="interface-WorkGraphInput"></a>

**`WorkGraphInput`** · `packages/agent-factory/src/plan/work-graph.ts:26` · type · ×0 files · ×0 uses

```ts
export type WorkGraphInput
```

`standings`: of every plan record (`planStandings`). `waves`: in declared order.
`otherWaves`: the waves read by id, whatever their plan; `waves` may be among them.

<a id="interface-WorkTaskInput"></a>

**`WorkTaskInput`** · `packages/agent-factory/src/plan/work-graph.ts:17` · type · ×0 files · ×0 uses

```ts
export type WorkTaskInput
```

`failure`: why the task is blocked (`TaskView.failure`), null when unknown.
