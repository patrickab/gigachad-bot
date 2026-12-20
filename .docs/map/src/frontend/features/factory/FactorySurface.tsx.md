# `src/frontend/features/factory/FactorySurface.tsx`

A repo's factory tab: the board, or one task's view when the workspace item names a task.

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/factory/items.ts`](items.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](useFactoryTasks.ts.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](../pi/LegacySessionTab.tsx.md)

## Imported by

- [`src/frontend/features/factory/LazyFactory.ts`](LazyFactory.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactorySurface`](#interface-FactorySurface) | function | ×0 | ×0 | Public entry of the factory feature: a repo's board, or the task a `factory` workspace item names. | `src/frontend/features/factory/FactorySurface.tsx:18-32` |

<a id="interface-FactorySurface"></a>

**`FactorySurface`** · `src/frontend/features/factory/FactorySurface.tsx:18-32` · function · ×0 files · ×0 uses

```tsx
export function FactorySurface({ item }: { item: WorkspaceItem })
```

Public entry of the factory feature: a repo's board, or the task a `factory` workspace item names.
