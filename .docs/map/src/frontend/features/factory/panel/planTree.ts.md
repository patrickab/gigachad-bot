# `src/frontend/features/factory/panel/planTree.ts`

Builds the tree of a plan card from the brainstorm graph, and derives the statuses of plans and their work

Consumes:
- The brainstorm graph's nodes with their `from`, spans, states and agent figures
- A plan's specifications and points, or the settled figures of an ended plan that is not loaded

Provides:
- One tree per plan with a branch per specification and per wave serving none, with status, times, tokens and cost
- The status of a plan, specification, wave or task without building a tree, which the factory overview's dots also show

Invariants:
- Rows are linked only by the graph nodes' `from`, never by matching titles or times
- Figures of a loaded plan sum the agents' own values, each agent once, because wave and plan node figures count a shared agent under every wave; an unloaded plan shows its settled figures

Facts:
- A landed specification is done; otherwise its status is the first of blocked, running, landing, waiting, done, cancelled that any wave naming it has, and waiting without waves
- A plan that neither landed nor was cancelled is blocked or landing only by its specifications and its waves serving none: agents also run during a review
- A factory state the status table does not list counts as running
- A sum of tokens or cost is null as soon as one agent's is unknown

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanTree`](#interface-PlanTree) | interface | ×4 | ×5 |  | `src/frontend/features/factory/panel/planTree.ts:53-60` |
| [`TreeStatus`](#interface-TreeStatus) | type | ×3 | ×7 |  | `src/frontend/features/factory/panel/planTree.ts:10` |
| [`tierOf`](#interface-tierOf) | constant | ×2 | ×2 |  | `src/frontend/features/factory/panel/planTree.ts:82` |
| [`workStatus`](#interface-workStatus) | constant | ×2 | ×2 | A wave's or task's status from its factory state. | `src/frontend/features/factory/panel/planTree.ts:85` |
| [`PlanTreeAgent`](#interface-PlanTreeAgent) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/planTree.ts:16-26` |
| [`PlanTreeBranch`](#interface-PlanTreeBranch) | interface | ×1 | ×5 |  | `src/frontend/features/factory/panel/planTree.ts:42-52` |
| [`PlanTreeSummary`](#interface-PlanTreeSummary) | interface | ×1 | ×5 |  | `src/frontend/features/factory/panel/planTree.ts:34-41` |
| [`PlanTreeTask`](#interface-PlanTreeTask) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/planTree.ts:27-33` |
| [`TreeSpan`](#interface-TreeSpan) | interface | ×1 | ×2 | `endedMs` is null while running. | `src/frontend/features/factory/panel/planTree.ts:12` |
| [`TreeTokens`](#interface-TreeTokens) | type | ×1 | ×2 | `input` is the uncached input. | `src/frontend/features/factory/panel/planTree.ts:14` |
| [`childrenOfKind`](#interface-childrenOfKind) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planTree.ts:138-141` |
| [`planStatus`](#interface-planStatus) | function | ×1 | ×1 | The status of a plan's tree, without building the tree. | `src/frontend/features/factory/panel/planTree.ts:241-254` |
| [`planTree`](#interface-planTree) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planTree.ts:268-298` |
| [`settledPlanTree`](#interface-settledPlanTree) | function | ×1 | ×1 | The tree of an ended plan that is not loaded. | `src/frontend/features/factory/panel/planTree.ts:257-266` |
| [`specificationStatus`](#interface-specificationStatus) | function | ×1 | ×1 | Counts every wave that names the specification, also one the tree shows under another branch. | `src/frontend/features/factory/panel/planTree.ts:154-158` |
| [`PlanTreeGraph`](#interface-PlanTreeGraph) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/planTree.ts:62-67` |
| [`PlanTreeSource`](#interface-PlanTreeSource) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/planTree.ts:68-73` |

<a id="interface-PlanTree"></a>

**`PlanTree`** · `src/frontend/features/factory/panel/planTree.ts:53-60` · interface · ×4 files · ×5 uses

```ts
export interface PlanTree
```

<a id="interface-TreeStatus"></a>

**`TreeStatus`** · `src/frontend/features/factory/panel/planTree.ts:10` · type · ×3 files · ×7 uses

```ts
export type TreeStatus
```

<a id="interface-tierOf"></a>

**`tierOf`** · `src/frontend/features/factory/panel/planTree.ts:82` · constant · ×2 files · ×2 uses

```ts
export const tierOf
```

<a id="interface-workStatus"></a>

**`workStatus`** · `src/frontend/features/factory/panel/planTree.ts:85` · constant · ×2 files · ×2 uses

```ts
export const workStatus
```

A wave's or task's status from its factory state.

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

**`TreeSpan`** · `src/frontend/features/factory/panel/planTree.ts:12` · interface · ×1 files · ×2 uses

```ts
export interface TreeSpan
```

`endedMs` is null while running.

<a id="interface-TreeTokens"></a>

**`TreeTokens`** · `src/frontend/features/factory/panel/planTree.ts:14` · type · ×1 files · ×2 uses

```ts
export type TreeTokens
```

`input` is the uncached input.

<a id="interface-childrenOfKind"></a>

**`childrenOfKind`** · `src/frontend/features/factory/panel/planTree.ts:138-141` · function · ×1 files · ×1 uses

```ts
export function childrenOfKind(parents: readonly BrainstormGraphNode[], kind: string, graph: PlanTreeGraph): BrainstormGraphNode[]
```

<a id="interface-planStatus"></a>

**`planStatus`** · `src/frontend/features/factory/panel/planTree.ts:241-254` · function · ×1 files · ×1 uses

```ts
export function planStatus(plan: BrainstormGraphNode, specifications: readonly BrainstormGraphNode[], graph: PlanTreeGraph): TreeStatus
```

The status of a plan's tree, without building the tree.

<a id="interface-planTree"></a>

**`planTree`** · `src/frontend/features/factory/panel/planTree.ts:268-298` · function · ×1 files · ×1 uses

```ts
export function planTree({ plan, specifications, planPoints, pointsByRecord }: PlanTreeSource, graph: PlanTreeGraph): PlanTree
```

<a id="interface-settledPlanTree"></a>

**`settledPlanTree`** · `src/frontend/features/factory/panel/planTree.ts:257-266` · function · ×1 files · ×1 uses

```ts
export function settledPlanTree(plan: BrainstormGraphNode, settled: BrainstormSettledPlan): PlanTree
```

The tree of an ended plan that is not loaded.

<a id="interface-specificationStatus"></a>

**`specificationStatus`** · `src/frontend/features/factory/panel/planTree.ts:154-158` · function · ×1 files · ×1 uses

```ts
export function specificationStatus(specification: BrainstormGraphNode, graph: PlanTreeGraph): TreeStatus
```

Counts every wave that names the specification, also one the tree shows under another branch.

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
