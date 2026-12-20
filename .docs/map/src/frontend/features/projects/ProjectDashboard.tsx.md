# `src/frontend/features/projects/ProjectDashboard.tsx`

A project's kanban board: cards drag between columns, click to advance, right-click to go back.

## Directory

- [`src/frontend/features/projects/`](../projects.md)

## Imports

- [`src/frontend/components/ui/BoardColumn.tsx`](../../components/ui/BoardColumn.tsx.md)
- [`src/frontend/components/ui/Dialog.tsx`](../../components/ui/Dialog.tsx.md)
- [`src/frontend/components/ui/ElevatedContainer.tsx`](../../components/ui/ElevatedContainer.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/projects/LazyProjectDashboard.ts`](LazyProjectDashboard.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProjectDashboard`](#interface-ProjectDashboard) | function | ×0 | ×0 | Kanban board for the project `slug`. Cards drag between columns, click to advance, right-click to go back. | `src/frontend/features/projects/ProjectDashboard.tsx:154-302` |

<a id="interface-ProjectDashboard"></a>

**`ProjectDashboard`** · `src/frontend/features/projects/ProjectDashboard.tsx:154-302` · function · ×0 files · ×0 uses

```tsx
export function ProjectDashboard({ slug, onClose }: { slug: string; onClose: () => void })
```

Kanban board for the project `slug`. Cards drag between columns, click to advance, right-click to go back.
