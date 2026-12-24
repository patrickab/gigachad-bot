# `src/frontend/lib/domain/workGraph.ts`

The factory's one graph of plans, waves and tasks (contract work-graph): `work` of the `brainstorm.get` answer.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](../../features/pi/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraph.tsx`](../../features/pi/planGraph/PlanGraph.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`](../../features/pi/planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](../../features/pi/planGraph/PlanGraphSurface.tsx.md)
- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](../../features/pi/planGraph/planGraphModel.ts.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](../../features/pi/useBrainstorm.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](brainstorm.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](factoryAnswers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkGraph`](#interface-WorkGraph) | type | ×7 | ×10 |  | `src/frontend/lib/domain/workGraph.ts:36` |
| [`WorkNode`](#interface-WorkNode) | type | ×4 | ×16 |  | `src/frontend/lib/domain/workGraph.ts:20-35` |
| [`WorkLink`](#interface-WorkLink) | type | ×2 | ×3 | `fulfilled`: the dependency no longer holds the node back. `reason`: the text of a plan's link; null for waves and… | `src/frontend/lib/domain/workGraph.ts:17` |
| [`WorkKind`](#interface-WorkKind) | type | ×1 | ×2 |  | `src/frontend/lib/domain/workGraph.ts:6` |
| [`WorkState`](#interface-WorkState) | type | ×1 | ×6 | - draft: a plan the owner has not approved | `src/frontend/lib/domain/workGraph.ts:15` |
| [`WorkAction`](#interface-WorkAction) | type | ×0 | ×0 | What the owner may do to a plan now through `brainstorm.call` (contract plan-links). | `src/frontend/lib/domain/workGraph.ts:19` |

<a id="interface-WorkGraph"></a>

**`WorkGraph`** · `src/frontend/lib/domain/workGraph.ts:36` · type · ×7 files · ×10 uses

```ts
export type WorkGraph
```

<a id="interface-WorkNode"></a>

**`WorkNode`** · `src/frontend/lib/domain/workGraph.ts:20-35` · type · ×4 files · ×16 uses

```ts
export type WorkNode
```

<a id="interface-WorkLink"></a>

**`WorkLink`** · `src/frontend/lib/domain/workGraph.ts:17` · type · ×2 files · ×3 uses

```ts
export type WorkLink
```

`fulfilled`: the dependency no longer holds the node back. `reason`: the text of a plan's link; null for waves and tasks.

<a id="interface-WorkKind"></a>

**`WorkKind`** · `src/frontend/lib/domain/workGraph.ts:6` · type · ×1 files · ×2 uses

```ts
export type WorkKind
```

<a id="interface-WorkState"></a>

**`WorkState`** · `src/frontend/lib/domain/workGraph.ts:15` · type · ×1 files · ×6 uses

```ts
export type WorkState
```

- draft: a plan the owner has not approved
- waiting: starts by itself once every `after` link is fulfilled
- ready: nothing left to wait for, not started yet
- done: a landed plan, a merged wave, a merged task
- cancelled: final without result
- stuck: does not go on by itself

<a id="interface-WorkAction"></a>

**`WorkAction`** · `src/frontend/lib/domain/workGraph.ts:19` · type · ×0 files · ×0 uses

```ts
export type WorkAction
```

What the owner may do to a plan now through `brainstorm.call` (contract plan-links).
