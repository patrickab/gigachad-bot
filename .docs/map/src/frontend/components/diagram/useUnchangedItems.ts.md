# `src/frontend/components/diagram/useUnchangedItems.ts`

Keeps unchanged diagram cards and connections as the same objects so React Flow does not redraw them.

Provides:
- Reuse of previous objects, lists and properties whose content is equal, for items with an id and for single values

Facts:
- Only plain objects, arrays, maps and sets are compared by content; anything else counts only as itself
- Meant for read-only diagrams; callers memoize the input because each new object is compared in full

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](../../features/factory/panel/FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../../features/factory/panel/FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](../../features/factory/panel/UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/decisionsByNodeId.ts`](../../features/factory/panel/decisionsByNodeId.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](../../features/factory/panel/planGraph/PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](../../features/factory/panel/usePlanPages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUnchangedValue`](#interface-useUnchangedValue) | function | ×5 | ×7 | The value given in the render before while its content is the same, else the new one. Memoize `value`: each new object… | `src/frontend/components/diagram/useUnchangedItems.ts:54-57` |
| [`useUnchangedItems`](#interface-useUnchangedItems) | function | ×1 | ×2 | The given items, as the objects of the render before where their content is the same; so too the list and the parts of… | `src/frontend/components/diagram/useUnchangedItems.ts:60-63` |

<a id="interface-useUnchangedValue"></a>

**`useUnchangedValue`** · `src/frontend/components/diagram/useUnchangedItems.ts:54-57` · function · ×5 files · ×7 uses

```ts
export function useUnchangedValue<T>(value: T): T
```

The value given in the render before while its content is the same, else the new one. Memoize `value`: each new object is compared in full.

<a id="interface-useUnchangedItems"></a>

**`useUnchangedItems`** · `src/frontend/components/diagram/useUnchangedItems.ts:60-63` · function · ×1 files · ×2 uses

```ts
export function useUnchangedItems<T extends Item>(items: T[]): T[]
```

The given items, as the objects of the render before where their content is the same; so too the list and the parts of a changed item.
