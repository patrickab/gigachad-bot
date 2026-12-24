# `src/frontend/features/factory/FactorySurface.tsx`

The factory tab of a repository: shows its task board, or one task's screen when the tab names a task
Entry: The factory tab

Connects the factory screens to the app's tabs. Moving between board and task, or opening an agent's session, replaces what the workspace shows instead of keeping its own navigation.

Consumes:
- A workspace item of kind `factory`, whose path names the repository and optionally a task

Provides:
- Opens an agent session as its thread, or as a read-only transcript

Invariants:
- The task screen is keyed by task id: its timeline and session readers are bound to one task per mount

Facts:
- A failed session lookup still opens the session tab, which retries and shows the error
- Only the board has its own error boundary here; the task screen has none in this file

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
