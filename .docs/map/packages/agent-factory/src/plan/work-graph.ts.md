# `packages/agent-factory/src/plan/work-graph.ts`

Builds the graph of a brainstorm's plans, waves and tasks: the state of each, what it waits for and its progress

People and agents following a brainstorm need one picture of all its work. This file turns records gathered elsewhere into nodes that say in one state, a cause as code and one sentence whether each piece goes on by itself or needs someone, and which actions the owner has on a plan.

Consumes:
- The standing of every plan record, which decides a plan's state, reason, cause, waited-for waves and links
- The waves in declared order with their tasks, whether a wave stands still or is stuck, whether its gate proof runs and which slot a wave or task waits for
- The stored reason a wave or task is blocked for, from which its cause follows
- The upstreams of every wave that is not final, looked up by the caller, with how far each is
- The specification records, for the links of final waves

Provides:
- All plan nodes, then the waves by plan, then the tasks by wave
- On each waiting or stuck node a cause and `waitsFor`, the ids of nodes of this graph it directly waits for now
- A wave's links to its upstream waves, also of other plans, each with the reason stored for it and whether it still holds back the wave's next step
- The owner's actions on a plan that has not started: a draft can be approved and parked, a parked plan can only be unparked, any other can have its approval withdrawn
- `waitingFor` on a waiting wave (gate proof, cores or pi-slot) or task (cores or pi-slot) that waits for no dependency

Invariants:
- Pure: it reads no file and no process
- Every plan record needs a standing in the input, else building the graph throws
- `waitsFor` names only nodes of the graph: a plan's standing is filtered to its wave nodes
- A wave not final that is missing in the upstreams counts as one without links

Facts:
- A link's step is the start for a wave not started and the merge after it, so a link can be fulfilled while the wave is queued and unfulfilled once it runs
- An upstream without a wave (no wave yet, deleted, unreadable) is no link and only named in the reason text; a link can name a wave that is no node
- A wave held back by a cancelled, deleted or stuck upstream is stuck, by any other it is waiting; the reason text names every upstream that holds it
- A started wave with its tasks over and its merge held back by a link reads waiting or stuck, with work of its own it reads running
- A final wave's links are all fulfilled; they come from its goals' records, for a wave without goals from the waves its record names
- Two links to the same wave show as one, with the reason of the first
- A wave waiting for a slot reads running while one of its tasks is in state running or merging without a slot wait; a reviewing task, a reviewer or an orchestrator does not count, since they may themselves be queued for the slot
- A merged, cancelled, interrupted, blocked or stuck wave is judged by that before any proof, slot or upstream
- A stuck wave's reason is its standstill's and it waits for the standstill's tasks; a standstill its orchestrator is still to be told of does not make the wave stuck
- Pending tasks of a wave waiting for its proof read waiting without `waitingFor`, with the cause `start_pending`
- A wave belongs to the first plan record that claims its store; a wave no plan claims is left out
- Waves and tasks offer no actions
- A done plan or wave with parts shows full progress, whatever was declared after it; a task has no progress

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave-graph/waiting.ts`](../wave-graph/waiting.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workGraph`](#interface-workGraph) | function | ×2 | ×2 | Every plan, then every wave by plan, then every task by wave. | `packages/agent-factory/src/plan/work-graph.ts:202-214` |
| [`WorkTaskInput`](#interface-WorkTaskInput) | type | ×1 | ×1 | `reason`, `failure`: why the task is blocked (`TaskView`), null when unknown. | `packages/agent-factory/src/plan/work-graph.ts:33` |
| [`WorkWaveInput`](#interface-WorkWaveInput) | type | ×1 | ×1 | `isBuilt`: what `WaveFold` says. `isProofRunning`: its tasks may not start yet, the gate proof of its base runs.… | `packages/agent-factory/src/plan/work-graph.ts:39` |
| [`WorkGraphInput`](#interface-WorkGraphInput) | type | ×0 | ×0 | `standings`: of every plan record (`planStandings`). `waves`: in declared order. `upstreams`: of every wave not final… | `packages/agent-factory/src/plan/work-graph.ts:44` |

<a id="interface-workGraph"></a>

**`workGraph`** · `packages/agent-factory/src/plan/work-graph.ts:202-214` · function · ×2 files · ×2 uses

```ts
export function workGraph(input: WorkGraphInput): WorkGraph
```

Every plan, then every wave by plan, then every task by wave.

<a id="interface-WorkTaskInput"></a>

**`WorkTaskInput`** · `packages/agent-factory/src/plan/work-graph.ts:33` · type · ×1 files · ×1 uses

```ts
export type WorkTaskInput
```

`reason`, `failure`: why the task is blocked (`TaskView`), null when unknown.

<a id="interface-WorkWaveInput"></a>

**`WorkWaveInput`** · `packages/agent-factory/src/plan/work-graph.ts:39` · type · ×1 files · ×1 uses

```ts
export type WorkWaveInput
```

`isBuilt`: what `WaveFold` says. `isProofRunning`: its tasks may not start yet, the gate proof of its base runs.
`after` is read only of a final wave without goals; any other wave's links are its `upstreams` or its goals'.

<a id="interface-WorkGraphInput"></a>

**`WorkGraphInput`** · `packages/agent-factory/src/plan/work-graph.ts:44` · type · ×0 files · ×0 uses

```ts
export type WorkGraphInput
```

`standings`: of every plan record (`planStandings`). `waves`: in declared order.
`upstreams`: of every wave not final (`waveUpstreams`), by wave id.
