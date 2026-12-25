# `packages/agent-factory/src/plan/work-graph.ts`

Builds the graph of a brainstorm's plans, waves and tasks: the state of each, what it waits for and its progress

People and agents following a brainstorm need one picture of all its work. This file turns records gathered elsewhere into nodes that say in one state and one sentence whether each piece goes on by itself or needs someone, and which actions the owner has on a plan.

Consumes:
- The standing of every plan record, which decides a plan's state, reason and links
- The waves in declared order with their tasks, whether a wave's gate proof runs and which slot a wave or task waits for, and the stage of waves outside the plan that a wave waits for

Provides:
- All plan nodes, then the waves by plan, then the tasks by wave
- The owner's actions on a plan that has not started: a draft can be approved, parked and have its links edited, a parked plan can only be unparked, any other can have its approval withdrawn and its links edited
- `waitingFor` on a waiting wave (gate proof, cores or pi-slot) or task (cores or pi-slot) that waits for no dependency

Invariants:
- Pure: it reads no file and no process
- Every plan record needs a standing in the input, else building the graph throws

Facts:
- A wave waiting for a slot reads running while one of its tasks is in state running or merging without a slot wait; a reviewing task, a reviewer or an orchestrator does not count, since they may themselves be queued for the slot
- A merged, cancelled, interrupted, queued, blocked or stuck wave is judged by that before any proof or slot wait
- Pending tasks of a wave waiting for its proof read waiting without `waitingFor`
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
| [`workGraph`](#interface-workGraph) | function | ×2 | ×2 | Every plan, then every wave by plan, then every task by wave. | `packages/agent-factory/src/plan/work-graph.ts:180-191` |
| [`OtherWave`](#interface-OtherWave) | type | ×1 | ×1 | What is known of a wave outside the plan of the wave that names it. | `packages/agent-factory/src/plan/work-graph.ts:25` |
| [`WorkTaskInput`](#interface-WorkTaskInput) | type | ×1 | ×1 | `failure`: why the task is blocked (`TaskView.failure`), null when unknown. | `packages/agent-factory/src/plan/work-graph.ts:20` |
| [`WorkWaveInput`](#interface-WorkWaveInput) | type | ×1 | ×1 | `isProofRunning`: its tasks may not start yet, the gate proof of its base runs. | `packages/agent-factory/src/plan/work-graph.ts:23` |
| [`WorkGraphInput`](#interface-WorkGraphInput) | type | ×0 | ×0 | `standings`: of every plan record (`planStandings`). `waves`: in declared order. `otherWaves`: the waves read by id,… | `packages/agent-factory/src/plan/work-graph.ts:30` |

<a id="interface-workGraph"></a>

**`workGraph`** · `packages/agent-factory/src/plan/work-graph.ts:180-191` · function · ×2 files · ×2 uses

```ts
export function workGraph(input: WorkGraphInput): WorkGraph
```

Every plan, then every wave by plan, then every task by wave.

<a id="interface-OtherWave"></a>

**`OtherWave`** · `packages/agent-factory/src/plan/work-graph.ts:25` · type · ×1 files · ×1 uses

```ts
export type OtherWave
```

What is known of a wave outside the plan of the wave that names it.

<a id="interface-WorkTaskInput"></a>

**`WorkTaskInput`** · `packages/agent-factory/src/plan/work-graph.ts:20` · type · ×1 files · ×1 uses

```ts
export type WorkTaskInput
```

`failure`: why the task is blocked (`TaskView.failure`), null when unknown.

<a id="interface-WorkWaveInput"></a>

**`WorkWaveInput`** · `packages/agent-factory/src/plan/work-graph.ts:23` · type · ×1 files · ×1 uses

```ts
export type WorkWaveInput
```

`isProofRunning`: its tasks may not start yet, the gate proof of its base runs.

<a id="interface-WorkGraphInput"></a>

**`WorkGraphInput`** · `packages/agent-factory/src/plan/work-graph.ts:30` · type · ×0 files · ×0 uses

```ts
export type WorkGraphInput
```

`standings`: of every plan record (`planStandings`). `waves`: in declared order.
`otherWaves`: the waves read by id, whatever their plan; `waves` may be among them.
