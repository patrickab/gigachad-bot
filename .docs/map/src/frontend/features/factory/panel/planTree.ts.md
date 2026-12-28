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
| [`PlanTree`](#interface-PlanTree) | interface | ×3 | ×4 |  | `src/frontend/features/factory/panel/planTree.ts:53-60` |
| [`TreeStatus`](#interface-TreeStatus) | type | ×2 | ×5 |  | `src/frontend/features/factory/panel/planTree.ts:9` |
| [`tierOf`](#interface-tierOf) | constant | ×2 | ×2 |  | `src/frontend/features/factory/panel/planTree.ts:82` |
| [`PlanTreeAgent`](#interface-PlanTreeAgent) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/planTree.ts:16-26` |
| [`PlanTreeBranch`](#interface-PlanTreeBranch) | interface | ×1 | ×5 |  | `src/frontend/features/factory/panel/planTree.ts:42-52` |
| [`PlanTreeSummary`](#interface-PlanTreeSummary) | interface | ×1 | ×5 |  | `src/frontend/features/factory/panel/planTree.ts:34-41` |
| [`PlanTreeTask`](#interface-PlanTreeTask) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/planTree.ts:27-33` |
| [`TreeSpan`](#interface-TreeSpan) | interface | ×1 | ×2 | `endedMs` is null while running. | `src/frontend/features/factory/panel/planTree.ts:11` |
| [`TreeTokens`](#interface-TreeTokens) | interface | ×1 | ×2 | An older factory release reports no cache kinds: they are null | `src/frontend/features/factory/panel/planTree.ts:14` |
| [`nodesInGraphOrder`](#interface-nodesInGraphOrder) | function | ×1 | ×1 | Never walks the whole graph: every row of every plan would repeat that | `src/frontend/features/factory/panel/planTree.ts:137-140` |
| [`planTree`](#interface-planTree) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planTree.ts:242-275` |
| [`settledPlanTree`](#interface-settledPlanTree) | function | ×1 | ×1 | The tree of an ended plan that is not loaded. | `src/frontend/features/factory/panel/planTree.ts:231-240` |
| [`PlanTreeGraph`](#interface-PlanTreeGraph) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/planTree.ts:62-67` |
| [`PlanTreeSource`](#interface-PlanTreeSource) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/planTree.ts:68-73` |

<a id="interface-PlanTree"></a>

**`PlanTree`** · `src/frontend/features/factory/panel/planTree.ts:53-60` · interface · ×3 files · ×4 uses

```ts
export interface PlanTree
```

<a id="interface-TreeStatus"></a>

**`TreeStatus`** · `src/frontend/features/factory/panel/planTree.ts:9` · type · ×2 files · ×5 uses

```ts
export type TreeStatus
```

<a id="interface-tierOf"></a>

**`tierOf`** · `src/frontend/features/factory/panel/planTree.ts:82` · constant · ×2 files · ×2 uses

```ts
export const tierOf
```

<a id="interface-PlanTreeAgent"></a>

**`PlanTreeAgent`** · `src/frontend/features/factory/panel/planTree.ts:16-26` · interface · ×1 files · ×1 uses

```ts
export interface PlanTreeAgent
```

<a id="interface-PlanTreeBranch"></a>

**`PlanTreeBranch`** · `src/frontend/features/factory/panel/planTree.ts:42-52` · interface · ×1 files · ×5 uses

```ts
export interface PlanTreeBranch
```

<a id="interface-PlanTreeSummary"></a>

**`PlanTreeSummary`** · `src/frontend/features/factory/panel/planTree.ts:34-41` · interface · ×1 files · ×5 uses

```ts
export interface PlanTreeSummary
```

<a id="interface-PlanTreeTask"></a>

**`PlanTreeTask`** · `src/frontend/features/factory/panel/planTree.ts:27-33` · interface · ×1 files · ×1 uses

```ts
export interface PlanTreeTask
```

<a id="interface-TreeSpan"></a>

**`TreeSpan`** · `src/frontend/features/factory/panel/planTree.ts:11` · interface · ×1 files · ×2 uses

```ts
export interface TreeSpan
```

`endedMs` is null while running.

<a id="interface-TreeTokens"></a>

**`TreeTokens`** · `src/frontend/features/factory/panel/planTree.ts:14` · interface · ×1 files · ×2 uses

```ts
export interface TreeTokens
```

An older factory release reports no cache kinds: they are null

<a id="interface-nodesInGraphOrder"></a>

**`nodesInGraphOrder`** · `src/frontend/features/factory/panel/planTree.ts:137-140` · function · ×1 files · ×1 uses

```ts
export function nodesInGraphOrder(ids: ReadonlySet<string>, graph: Pick<PlanTreeGraph, "nodeById" | "positionById">): BrainstormGraphNode[]
```

Never walks the whole graph: every row of every plan would repeat that

<a id="interface-planTree"></a>

**`planTree`** · `src/frontend/features/factory/panel/planTree.ts:242-275` · function · ×1 files · ×1 uses

```ts
export function planTree({ plan, specifications, planPoints, pointsByRecord }: PlanTreeSource, graph: PlanTreeGraph): PlanTree
```

<a id="interface-settledPlanTree"></a>

**`settledPlanTree`** · `src/frontend/features/factory/panel/planTree.ts:231-240` · function · ×1 files · ×1 uses

```ts
export function settledPlanTree(plan: BrainstormGraphNode, settled: BrainstormSettledPlan): PlanTree
```

The tree of an ended plan that is not loaded.

<a id="interface-PlanTreeGraph"></a>

**`PlanTreeGraph`** · `src/frontend/features/factory/panel/planTree.ts:62-67` · interface · ×0 files · ×0 uses

```ts
export interface PlanTreeGraph
```

<a id="interface-PlanTreeSource"></a>

**`PlanTreeSource`** · `src/frontend/features/factory/panel/planTree.ts:68-73` · interface · ×0 files · ×0 uses

```ts
export interface PlanTreeSource
```
