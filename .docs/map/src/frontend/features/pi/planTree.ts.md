# `src/frontend/features/pi/planTree.ts`

A plan card's tree: the model between the brainstorm graph and the plan card's view (contract plan-tree-model).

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
| [`PlanTree`](#interface-PlanTree) | interface | ×2 | ×2 |  | `src/frontend/features/pi/planTree.ts:74-83` |
| [`tierOf`](#interface-tierOf) | constant | ×2 | ×2 |  | `src/frontend/features/pi/planTree.ts:108` |
| [`PlanTreeAgent`](#interface-PlanTreeAgent) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planTree.ts:25-39` |
| [`PlanTreeBranch`](#interface-PlanTreeBranch) | interface | ×1 | ×3 |  | `src/frontend/features/pi/planTree.ts:59-73` |
| [`PlanTreeSummary`](#interface-PlanTreeSummary) | interface | ×1 | ×3 | The figures of a plan or branch row; tokens and cost sum the agents below, each once. | `src/frontend/features/pi/planTree.ts:50-58` |
| [`PlanTreeTask`](#interface-PlanTreeTask) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planTree.ts:40-48` |
| [`TreeSpan`](#interface-TreeSpan) | interface | ×1 | ×2 | Epoch milliseconds of a graph `span`; endedMs null while running (the view draws it to now). | `src/frontend/features/pi/planTree.ts:21` |
| [`TreeStatus`](#interface-TreeStatus) | type | ×1 | ×3 | running: started, not ended; waiting: not started; done: ended (merged, done, landed). | `src/frontend/features/pi/planTree.ts:19` |
| [`TreeTokens`](#interface-TreeTokens) | interface | ×1 | ×3 | input = uncached input; cacheRead/cacheWrite null when the factory did not report them (older answer). | `src/frontend/features/pi/planTree.ts:23` |
| [`planTree`](#interface-planTree) | function | ×1 | ×1 | A plan card's tree: its specification and minors branches in merge order, with the plan's own agents and figures. | `src/frontend/features/pi/planTree.ts:256-289` |
| [`PlanTreeGraph`](#interface-PlanTreeGraph) | interface | ×0 | ×0 | The indexed brainstorm graph; both maps in graph order. | `src/frontend/features/pi/planTree.ts:86-90` |
| [`PlanTreeSource`](#interface-PlanTreeSource) | interface | ×0 | ×0 | What a plan's tree is built from. | `src/frontend/features/pi/planTree.ts:92-100` |

<a id="interface-PlanTree"></a>

**`PlanTree`** · `src/frontend/features/pi/planTree.ts:74-83` · interface · ×2 files · ×2 uses

```ts
export interface PlanTree
```

<a id="interface-tierOf"></a>

**`tierOf`** · `src/frontend/features/pi/planTree.ts:108` · constant · ×2 files · ×2 uses

```ts
export const tierOf
```

<a id="interface-PlanTreeAgent"></a>

**`PlanTreeAgent`** · `src/frontend/features/pi/planTree.ts:25-39` · interface · ×1 files · ×1 uses

```ts
export interface PlanTreeAgent
```

<a id="interface-PlanTreeBranch"></a>

**`PlanTreeBranch`** · `src/frontend/features/pi/planTree.ts:59-73` · interface · ×1 files · ×3 uses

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

<a id="interface-TreeStatus"></a>

**`TreeStatus`** · `src/frontend/features/pi/planTree.ts:19` · type · ×1 files · ×3 uses

```ts
export type TreeStatus
```

running: started, not ended; waiting: not started; done: ended (merged, done, landed).

<a id="interface-TreeTokens"></a>

**`TreeTokens`** · `src/frontend/features/pi/planTree.ts:23` · interface · ×1 files · ×3 uses

```ts
export interface TreeTokens
```

input = uncached input; cacheRead/cacheWrite null when the factory did not report them (older answer).

<a id="interface-planTree"></a>

**`planTree`** · `src/frontend/features/pi/planTree.ts:256-289` · function · ×1 files · ×1 uses

```ts
export function planTree({ plan, specifications, planPoints, points }: PlanTreeSource, graph: PlanTreeGraph): PlanTree
```

A plan card's tree: its specification and minors branches in merge order, with the plan's own agents and figures.

<a id="interface-PlanTreeGraph"></a>

**`PlanTreeGraph`** · `src/frontend/features/pi/planTree.ts:86-90` · interface · ×0 files · ×0 uses

```ts
export interface PlanTreeGraph
```

The indexed brainstorm graph; both maps in graph order.

<a id="interface-PlanTreeSource"></a>

**`PlanTreeSource`** · `src/frontend/features/pi/planTree.ts:92-100` · interface · ×0 files · ×0 uses

```ts
export interface PlanTreeSource
```

What a plan's tree is built from.
