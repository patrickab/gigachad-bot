# `src/frontend/features/pi/planTree.ts`

Builds a plan card's tree of specifications, tasks and agents with their status, timing, tokens and cost

A plan is built in waves of tasks by several agents, some of which serve many parts at once. This pure model groups the factory's graph into branches, one per specification plus one per wave of minor fixes, and sums the figures without counting anything twice. The brainstorm overview fills it into each plan card and the plan tree view draws it.

Consumes:
- The indexed brainstorm graph, the plan's specifications and the brainstorm's points

Provides:
- The tree of a plan with branches in merge order and the landing commit
- The tree types, which the fast-lane cards also build for single tasks
- The narrowing of a tier name to those the frontend knows

Invariants:
- Membership comes only from the graph's `from` links, never from ids, titles or times
- Each wave sits in one branch: the first specification it names, else a minors branch of its own
- An agent serving waves of several branches belongs to the plan, not to a branch
- Token and cost sums use each agent once and never a wave's or plan's own figure, which would count shared agents repeatedly
- The model holds no current time: a running span has no end and the view draws it to now

Facts:
- One agent with unknown cost or tokens makes that whole sum unknown (null), not a partial sum; an unknown cache read or write figure does so only for the sum of that cache kind
- An agent's status comes from its time span alone, a task's or wave's from its state
- A branch takes the status of its latest-started wave, unless its specification has landed
- Facts missing in older factory answers (span, cache tokens, commit) become null instead of failing

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/pi/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/pi/fastLaneCards.ts`](fastLaneCards.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanTree`](#interface-PlanTree) | interface | ×3 | ×4 |  | `src/frontend/features/pi/planTree.ts:74-83` |
| [`TreeStatus`](#interface-TreeStatus) | type | ×2 | ×5 | running: started, not ended; landing: reviewed or merged right now; waiting: not started; done: ended (merged, done,… | `src/frontend/features/pi/planTree.ts:19` |
| [`tierOf`](#interface-tierOf) | constant | ×2 | ×2 |  | `src/frontend/features/pi/planTree.ts:111` |
| [`PlanTreeAgent`](#interface-PlanTreeAgent) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planTree.ts:25-39` |
| [`PlanTreeBranch`](#interface-PlanTreeBranch) | interface | ×1 | ×4 |  | `src/frontend/features/pi/planTree.ts:59-73` |
| [`PlanTreeSummary`](#interface-PlanTreeSummary) | interface | ×1 | ×3 | The figures of a plan or branch row; tokens and cost sum the agents below, each once. | `src/frontend/features/pi/planTree.ts:50-58` |
| [`PlanTreeTask`](#interface-PlanTreeTask) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planTree.ts:40-48` |
| [`TreeSpan`](#interface-TreeSpan) | interface | ×1 | ×2 | Epoch milliseconds of a graph `span`; endedMs null while running (the view draws it to now). | `src/frontend/features/pi/planTree.ts:21` |
| [`TreeTokens`](#interface-TreeTokens) | interface | ×1 | ×2 | input = uncached input; cacheRead/cacheWrite null when the factory did not report them (older answer). | `src/frontend/features/pi/planTree.ts:23` |
| [`nodesInGraphOrder`](#interface-nodesInGraphOrder) | function | ×1 | ×1 | The nodes of `ids` in graph order; never walks the whole graph, which every row of every plan would repeat. | `src/frontend/features/pi/planTree.ts:167-170` |
| [`planTree`](#interface-planTree) | function | ×1 | ×1 | A plan card's tree: its specification and minors branches in merge order, with the plan's own agents and figures. | `src/frontend/features/pi/planTree.ts:268-301` |
| [`PlanTreeGraph`](#interface-PlanTreeGraph) | interface | ×0 | ×0 | The indexed brainstorm graph; every map in graph order. | `src/frontend/features/pi/planTree.ts:86-92` |
| [`PlanTreeSource`](#interface-PlanTreeSource) | interface | ×0 | ×0 | What a plan's tree is built from. | `src/frontend/features/pi/planTree.ts:94-102` |

<a id="interface-PlanTree"></a>

**`PlanTree`** · `src/frontend/features/pi/planTree.ts:74-83` · interface · ×3 files · ×4 uses

```ts
export interface PlanTree
```

<a id="interface-TreeStatus"></a>

**`TreeStatus`** · `src/frontend/features/pi/planTree.ts:19` · type · ×2 files · ×5 uses

```ts
export type TreeStatus
```

running: started, not ended; landing: reviewed or merged right now; waiting: not started; done: ended (merged, done, landed).

<a id="interface-tierOf"></a>

**`tierOf`** · `src/frontend/features/pi/planTree.ts:111` · constant · ×2 files · ×2 uses

```ts
export const tierOf
```

<a id="interface-PlanTreeAgent"></a>

**`PlanTreeAgent`** · `src/frontend/features/pi/planTree.ts:25-39` · interface · ×1 files · ×1 uses

```ts
export interface PlanTreeAgent
```

<a id="interface-PlanTreeBranch"></a>

**`PlanTreeBranch`** · `src/frontend/features/pi/planTree.ts:59-73` · interface · ×1 files · ×4 uses

```ts
export interface PlanTreeBranch
```

<a id="interface-PlanTreeSummary"></a>

**`PlanTreeSummary`** · `src/frontend/features/pi/planTree.ts:50-58` · interface · ×1 files · ×3 uses

```ts
export interface PlanTreeSummary
```

The figures of a plan or branch row; tokens and cost sum the agents below, each once.

<a id="interface-PlanTreeTask"></a>

**`PlanTreeTask`** · `src/frontend/features/pi/planTree.ts:40-48` · interface · ×1 files · ×1 uses

```ts
export interface PlanTreeTask
```

<a id="interface-TreeSpan"></a>

**`TreeSpan`** · `src/frontend/features/pi/planTree.ts:21` · interface · ×1 files · ×2 uses

```ts
export interface TreeSpan
```

Epoch milliseconds of a graph `span`; endedMs null while running (the view draws it to now).

<a id="interface-TreeTokens"></a>

**`TreeTokens`** · `src/frontend/features/pi/planTree.ts:23` · interface · ×1 files · ×2 uses

```ts
export interface TreeTokens
```

input = uncached input; cacheRead/cacheWrite null when the factory did not report them (older answer).

<a id="interface-nodesInGraphOrder"></a>

**`nodesInGraphOrder`** · `src/frontend/features/pi/planTree.ts:167-170` · function · ×1 files · ×1 uses

```ts
export function nodesInGraphOrder(ids: ReadonlySet<string>, graph: Pick<PlanTreeGraph, "nodeById" | "positionById">): BrainstormGraphNode[]
```

The nodes of `ids` in graph order; never walks the whole graph, which every row of every plan would repeat.

<a id="interface-planTree"></a>

**`planTree`** · `src/frontend/features/pi/planTree.ts:268-301` · function · ×1 files · ×1 uses

```ts
export function planTree({ plan, specifications, planPoints, points }: PlanTreeSource, graph: PlanTreeGraph): PlanTree
```

A plan card's tree: its specification and minors branches in merge order, with the plan's own agents and figures.

<a id="interface-PlanTreeGraph"></a>

**`PlanTreeGraph`** · `src/frontend/features/pi/planTree.ts:86-92` · interface · ×0 files · ×0 uses

```ts
export interface PlanTreeGraph
```

The indexed brainstorm graph; every map in graph order.

<a id="interface-PlanTreeSource"></a>

**`PlanTreeSource`** · `src/frontend/features/pi/planTree.ts:94-102` · interface · ×0 files · ×0 uses

```ts
export interface PlanTreeSource
```

What a plan's tree is built from.
