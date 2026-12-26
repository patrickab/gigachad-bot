# `packages/agent-factory/src/plan/brainstorm-graph.ts`

Computes how ideas, questions, decisions, plans, waves, tasks and agents relate, with status and cost per item.

Users see the brainstorm (the repository's shared planning records) as a graph from an idea down to the agents that built it. This pure calculation links the nodes and derives each one's status and cost; the views gather its input, and the approval uses the records-only form to find open questions and dead links.

Consumes:
- Brainstorm records with their `from` links, already read by the caller
- Per plan a status derived from its stores, and waves, tasks and agent runs with their time spans

Provides:
- One status per node and a mark on what waits for the owner: open questions and unapproved plans that are not parked
- Cost and tokens per node, null while none is known; questions, points and feedback get none
- Links to records that do not exist, listed on the node instead of being dropped

Invariants:
- No I/O: the result depends on the input alone
- Every walk keeps a visited set, because `from` links can form cycles
- An agent's run counts once per node, even when it is reached on several paths

Facts:
- A question is answered only while a live decision names it in `from`; no answered flag is stored
- A plan record is work for status but not for cost: the records above it sum the agents of its waves, which are work nodes themselves
- An open question anywhere below a node makes that node read open, before any work status counts; a parked idea or plan, an agent and a question, which keeps its own answered or open, are judged earlier
- A plan's own agents hang under every wave of its specifications, so they can appear under several parents; without such a wave they hang under the plan record

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/graph.ts`](graph.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](work-graph.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GraphAgentInput`](#interface-GraphAgentInput) | type | ×2 | ×3 | An agent's run belongs to its plan (`planName`) or to the wave or task `parentId`. `lastFact`: the time of the last… | `packages/agent-factory/src/plan/brainstorm-graph.ts:38` |
| [`GraphTaskInput`](#interface-GraphTaskInput) | type | ×2 | ×3 | `span` null before the task started; `commit` once its change merged. | `packages/agent-factory/src/plan/brainstorm-graph.ts:25` |
| [`PlanStatus`](#interface-PlanStatus) | type | ×2 | ×5 | A plan's status from its stores: `planned` names none, `building` names some not all landed, `landed` all landed,… | `packages/agent-factory/src/plan/brainstorm-graph.ts:32` |
| [`brainstormGraph`](#interface-brainstormGraph) | function | ×2 | ×2 |  | `packages/agent-factory/src/plan/brainstorm-graph.ts:60-199` |
| [`recordGraph`](#interface-recordGraph) | function | ×2 | ×2 | The graph of the brainstorm records alone, without the work they reached. | `packages/agent-factory/src/plan/brainstorm-graph.ts:202-204` |
| [`GraphPlanInput`](#interface-GraphPlanInput) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm-graph.ts:33` |
| [`GraphWaveInput`](#interface-GraphWaveInput) | type | ×1 | ×2 | `span` null before the wave started. | `packages/agent-factory/src/plan/brainstorm-graph.ts:27` |
| [`waveTitle`](#interface-waveTitle) | constant | ×1 | ×1 | A wave's title, alike in the relation graph and the work graph (`work-graph.ts`). | `packages/agent-factory/src/plan/brainstorm-graph.ts:58` |
| [`BrainstormGraphInput`](#interface-BrainstormGraphInput) | type | ×0 | ×0 |  | `packages/agent-factory/src/plan/brainstorm-graph.ts:39` |

<a id="interface-GraphAgentInput"></a>

**`GraphAgentInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:38` · type · ×2 files · ×3 uses

```ts
export type GraphAgentInput
```

An agent's run belongs to its plan (`planName`) or to the wave or task `parentId`. `lastFact`: the time of the last
fact its records hold of its run, null when they hold none.

<a id="interface-GraphTaskInput"></a>

**`GraphTaskInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:25` · type · ×2 files · ×3 uses

```ts
export type GraphTaskInput
```

`span` null before the task started; `commit` once its change merged.

<a id="interface-PlanStatus"></a>

**`PlanStatus`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:32` · type · ×2 files · ×5 uses

```ts
export type PlanStatus
```

A plan's status from its stores: `planned` names none, `building` names some not all landed, `landed` all landed,
`cancelled` every store has waves, all cancelled, and none landed.

<a id="interface-brainstormGraph"></a>

**`brainstormGraph`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:60-199` · function · ×2 files · ×2 uses

```ts
export function brainstormGraph(input: BrainstormGraphInput): BrainstormGraph
```

<a id="interface-recordGraph"></a>

**`recordGraph`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:202-204` · function · ×2 files · ×2 uses

```ts
export function recordGraph(logs: BrainstormLook["logs"]): BrainstormGraph
```

The graph of the brainstorm records alone, without the work they reached.

<a id="interface-GraphPlanInput"></a>

**`GraphPlanInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:33` · type · ×1 files · ×1 uses

```ts
export type GraphPlanInput
```

<a id="interface-GraphWaveInput"></a>

**`GraphWaveInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:27` · type · ×1 files · ×2 uses

```ts
export type GraphWaveInput
```

`span` null before the wave started.

<a id="interface-waveTitle"></a>

**`waveTitle`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:58` · constant · ×1 files · ×1 uses

```ts
export const waveTitle
```

A wave's title, alike in the relation graph and the work graph (`work-graph.ts`).

<a id="interface-BrainstormGraphInput"></a>

**`BrainstormGraphInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:39` · type · ×0 files · ×0 uses

```ts
export type BrainstormGraphInput
```
