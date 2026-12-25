# `src/frontend/components/diagram/useUnchangedItems.ts`

Keeps cards and connections of a read-only diagram the same objects while their content is: a diagram rebuilds its…

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imported by

- [`src/frontend/features/factory-panel/planGraph/PlanGraphSurface.tsx`](../../features/factory-panel/planGraph/PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUnchangedItems`](#interface-useUnchangedItems) | function | ×1 | ×2 | The given items, as the objects of the render before where their content is the same; the list itself too. | `src/frontend/components/diagram/useUnchangedItems.ts:48-51` |

<a id="interface-useUnchangedItems"></a>

**`useUnchangedItems`** · `src/frontend/components/diagram/useUnchangedItems.ts:48-51` · function · ×1 files · ×2 uses

```ts
export function useUnchangedItems<T extends Item>(items: T[]): T[]
```

The given items, as the objects of the render before where their content is the same; the list itself too.
