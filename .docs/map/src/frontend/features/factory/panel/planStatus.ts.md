# `src/frontend/features/factory/panel/planStatus.ts`

What the brainstorm graph says of the state of a plan, a goal (its `specification`), a wave and a task.

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LOOK_BY_STATUS`](#interface-LOOK_BY_STATUS) | constant | ×3 | ×7 |  | `src/frontend/features/factory/panel/planStatus.ts:8-15` |
| [`WorkStatus`](#interface-WorkStatus) | type | ×2 | ×3 |  | `src/frontend/features/factory/panel/planStatus.ts:6` |
| [`workStatus`](#interface-workStatus) | constant | ×2 | ×2 | A wave's or task's status from its factory state. | `src/frontend/features/factory/panel/planStatus.ts:32` |
| [`childrenOfKind`](#interface-childrenOfKind) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planStatus.ts:40-43` |
| [`planStatus`](#interface-planStatus) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planStatus.ts:54-67` |
| [`specificationStatus`](#interface-specificationStatus) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planStatus.ts:48-52` |
| [`tierOf`](#interface-tierOf) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planStatus.ts:29` |
| [`StatusGraph`](#interface-StatusGraph) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/planStatus.ts:17-22` |

<a id="interface-LOOK_BY_STATUS"></a>

**`LOOK_BY_STATUS`** · `src/frontend/features/factory/panel/planStatus.ts:8-15` · constant · ×3 files · ×7 uses

```ts
export const LOOK_BY_STATUS: Record<WorkStatus, StateLook>
```

<a id="interface-WorkStatus"></a>

**`WorkStatus`** · `src/frontend/features/factory/panel/planStatus.ts:6` · type · ×2 files · ×3 uses

```ts
export type WorkStatus
```

<a id="interface-workStatus"></a>

**`workStatus`** · `src/frontend/features/factory/panel/planStatus.ts:32` · constant · ×2 files · ×2 uses

```ts
export const workStatus
```

A wave's or task's status from its factory state.

<a id="interface-childrenOfKind"></a>

**`childrenOfKind`** · `src/frontend/features/factory/panel/planStatus.ts:40-43` · function · ×1 files · ×1 uses

```ts
export function childrenOfKind(parents: readonly BrainstormGraphNode[], kind: string, graph: StatusGraph): BrainstormGraphNode[]
```

<a id="interface-planStatus"></a>

**`planStatus`** · `src/frontend/features/factory/panel/planStatus.ts:54-67` · function · ×1 files · ×1 uses

```ts
export function planStatus(plan: BrainstormGraphNode, specifications: readonly BrainstormGraphNode[], graph: StatusGraph): WorkStatus
```

<a id="interface-specificationStatus"></a>

**`specificationStatus`** · `src/frontend/features/factory/panel/planStatus.ts:48-52` · function · ×1 files · ×1 uses

```ts
export function specificationStatus(specification: BrainstormGraphNode, graph: StatusGraph): WorkStatus
```

<a id="interface-tierOf"></a>

**`tierOf`** · `src/frontend/features/factory/panel/planStatus.ts:29` · constant · ×1 files · ×1 uses

```ts
export const tierOf
```

<a id="interface-StatusGraph"></a>

**`StatusGraph`** · `src/frontend/features/factory/panel/planStatus.ts:17-22` · interface · ×0 files · ×0 uses

```ts
export interface StatusGraph
```
