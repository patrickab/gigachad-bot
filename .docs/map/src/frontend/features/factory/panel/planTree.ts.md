# `src/frontend/features/factory/panel/planTree.ts`

Builds the tree of a plan card from the brainstorm graph: branches, tasks, agents and their figures

Consumes:
- The brainstorm graph's nodes with their `from`, spans, states and agent figures
- A plan's specifications and points, or the settled figures of an ended plan that is not loaded

Provides:
- One tree per plan with a branch per specification and per wave serving none, with status, times, tokens and cost

Invariants:
- Rows are linked only by the graph nodes' `from`, never by matching titles or times
- Figures of a loaded plan sum the agents' own values, each agent once, because wave and plan node figures count a shared agent under every wave; an unloaded plan shows its settled figures

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanTree`](#interface-PlanTree) | interface | ×3 | ×4 |  | `src/frontend/features/factory/panel/planTree.ts:75-84` |
| [`TreeStatus`](#interface-TreeStatus) | type | ×2 | ×5 | running: started, not ended; landing: reviewed or merged right now; waiting: not started; done: ended (merged, done,… | `src/frontend/features/factory/panel/planTree.ts:20` |
| [`tierOf`](#interface-tierOf) | constant | ×2 | ×2 |  | `src/frontend/features/factory/panel/planTree.ts:112` |
| [`PlanTreeAgent`](#interface-PlanTreeAgent) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/planTree.ts:26-40` |
| [`PlanTreeBranch`](#interface-PlanTreeBranch) | interface | ×1 | ×5 |  | `src/frontend/features/factory/panel/planTree.ts:60-74` |
| [`PlanTreeSummary`](#interface-PlanTreeSummary) | interface | ×1 | ×4 | The figures of a plan or branch row; tokens and cost sum the agents below, each once. | `src/frontend/features/factory/panel/planTree.ts:51-59` |
| [`PlanTreeTask`](#interface-PlanTreeTask) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/planTree.ts:41-49` |
| [`TreeSpan`](#interface-TreeSpan) | interface | ×1 | ×2 | Epoch milliseconds of a graph `span`; endedMs null while running (the view draws it to now). | `src/frontend/features/factory/panel/planTree.ts:22` |
| [`TreeTokens`](#interface-TreeTokens) | interface | ×1 | ×2 | input = uncached input; cacheRead/cacheWrite null when the factory did not report them (older answer). | `src/frontend/features/factory/panel/planTree.ts:24` |
| [`nodesInGraphOrder`](#interface-nodesInGraphOrder) | function | ×1 | ×1 | The nodes of `ids` in graph order; never walks the whole graph, which every row of every plan would repeat. | `src/frontend/features/factory/panel/planTree.ts:168-171` |
| [`planTree`](#interface-planTree) | function | ×1 | ×1 | A plan card's tree: its specification and minors branches in merge order, with the plan's own agents and figures. | `src/frontend/features/factory/panel/planTree.ts:281-314` |
| [`settledPlanTree`](#interface-settledPlanTree) | function | ×1 | ×1 | The tree of an ended plan that is not loaded: its figures and landing commit, without agents and branches. | `src/frontend/features/factory/panel/planTree.ts:269-278` |
| [`PlanTreeGraph`](#interface-PlanTreeGraph) | interface | ×0 | ×0 | The indexed brainstorm graph; every map in graph order. | `src/frontend/features/factory/panel/planTree.ts:87-93` |
| [`PlanTreeSource`](#interface-PlanTreeSource) | interface | ×0 | ×0 | What a plan's tree is built from. | `src/frontend/features/factory/panel/planTree.ts:95-103` |

<a id="interface-PlanTree"></a>

**`PlanTree`** · `src/frontend/features/factory/panel/planTree.ts:75-84` · interface · ×3 files · ×4 uses

```ts
export interface PlanTree
```

<a id="interface-TreeStatus"></a>

**`TreeStatus`** · `src/frontend/features/factory/panel/planTree.ts:20` · type · ×2 files · ×5 uses

```ts
export type TreeStatus
```

running: started, not ended; landing: reviewed or merged right now; waiting: not started; done: ended (merged, done, landed).

<a id="interface-tierOf"></a>

**`tierOf`** · `src/frontend/features/factory/panel/planTree.ts:112` · constant · ×2 files · ×2 uses

```ts
export const tierOf
```

<a id="interface-PlanTreeAgent"></a>

**`PlanTreeAgent`** · `src/frontend/features/factory/panel/planTree.ts:26-40` · interface · ×1 files · ×1 uses

```ts
export interface PlanTreeAgent
```

<a id="interface-PlanTreeBranch"></a>

**`PlanTreeBranch`** · `src/frontend/features/factory/panel/planTree.ts:60-74` · interface · ×1 files · ×5 uses

```ts
export interface PlanTreeBranch
```

<a id="interface-PlanTreeSummary"></a>

**`PlanTreeSummary`** · `src/frontend/features/factory/panel/planTree.ts:51-59` · interface · ×1 files · ×4 uses

```ts
export interface PlanTreeSummary
```

The figures of a plan or branch row; tokens and cost sum the agents below, each once.

<a id="interface-PlanTreeTask"></a>

**`PlanTreeTask`** · `src/frontend/features/factory/panel/planTree.ts:41-49` · interface · ×1 files · ×1 uses

```ts
export interface PlanTreeTask
```

<a id="interface-TreeSpan"></a>

**`TreeSpan`** · `src/frontend/features/factory/panel/planTree.ts:22` · interface · ×1 files · ×2 uses

```ts
export interface TreeSpan
```

Epoch milliseconds of a graph `span`; endedMs null while running (the view draws it to now).

<a id="interface-TreeTokens"></a>

**`TreeTokens`** · `src/frontend/features/factory/panel/planTree.ts:24` · interface · ×1 files · ×2 uses

```ts
export interface TreeTokens
```

input = uncached input; cacheRead/cacheWrite null when the factory did not report them (older answer).

<a id="interface-nodesInGraphOrder"></a>

**`nodesInGraphOrder`** · `src/frontend/features/factory/panel/planTree.ts:168-171` · function · ×1 files · ×1 uses

```ts
export function nodesInGraphOrder(ids: ReadonlySet<string>, graph: Pick<PlanTreeGraph, "nodeById" | "positionById">): BrainstormGraphNode[]
```

The nodes of `ids` in graph order; never walks the whole graph, which every row of every plan would repeat.

<a id="interface-planTree"></a>

**`planTree`** · `src/frontend/features/factory/panel/planTree.ts:281-314` · function · ×1 files · ×1 uses

```ts
export function planTree({ plan, specifications, planPoints, pointsByRecord }: PlanTreeSource, graph: PlanTreeGraph): PlanTree
```

A plan card's tree: its specification and minors branches in merge order, with the plan's own agents and figures.

<a id="interface-settledPlanTree"></a>

**`settledPlanTree`** · `src/frontend/features/factory/panel/planTree.ts:269-278` · function · ×1 files · ×1 uses

```ts
export function settledPlanTree(plan: BrainstormGraphNode, settled: BrainstormSettledPlan): PlanTree
```

The tree of an ended plan that is not loaded: its figures and landing commit, without agents and branches.

<a id="interface-PlanTreeGraph"></a>

**`PlanTreeGraph`** · `src/frontend/features/factory/panel/planTree.ts:87-93` · interface · ×0 files · ×0 uses

```ts
export interface PlanTreeGraph
```

The indexed brainstorm graph; every map in graph order.

<a id="interface-PlanTreeSource"></a>

**`PlanTreeSource`** · `src/frontend/features/factory/panel/planTree.ts:95-103` · interface · ×0 files · ×0 uses

```ts
export interface PlanTreeSource
```

What a plan's tree is built from.
