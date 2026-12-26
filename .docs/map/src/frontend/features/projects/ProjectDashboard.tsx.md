# `src/frontend/features/projects/ProjectDashboard.tsx`

A project's kanban board in a floating window: add, move and delete cards in Backlog, Doing and Done.

Consumes:
- The project's board and its card calls (add, move, delete) from the backend
- The app-wide undo for deletions, which delays the actual delete

Provides:
- Moving cards by dragging, by click to the next column and by right-click to the previous one, both cycling

Invariants:
- The board must be remounted per project through its `key`: otherwise a late answer lands on another project's board

State:
- The board is held in the component, with a reference to its newest version, from which a move takes the card to restore

Facts:
- A move shows at once and is reverted without a message when the call fails
- A board that fails to load closes its window
- A card waiting for its undoable delete is hidden here but still exists on the backend
- Entering and leaving a column while dragging is counted, because child elements fire leave events of their own
- A failed add keeps the dialog open with the typed text and shows the reason

## Directory

- [`src/frontend/features/projects/`](../projects.md)

## Imports

- [`src/frontend/components/ui/BoardColumn.tsx`](../../components/ui/BoardColumn.tsx.md)
- [`src/frontend/components/ui/Dialog.tsx`](../../components/ui/Dialog.tsx.md)
- [`src/frontend/components/ui/ElevatedContainer.tsx`](../../components/ui/ElevatedContainer.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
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
| [`ProjectDashboard`](#interface-ProjectDashboard) | function | ×0 | ×0 | Kanban board for the project `slug`. Cards drag between columns, click to advance, right-click to go back. | `src/frontend/features/projects/ProjectDashboard.tsx:160-306` |

<a id="interface-ProjectDashboard"></a>

**`ProjectDashboard`** · `src/frontend/features/projects/ProjectDashboard.tsx:160-306` · function · ×0 files · ×0 uses

```tsx
export function ProjectDashboard({ slug, onClose }: { slug: string; onClose: () => void })
```

Kanban board for the project `slug`. Cards drag between columns, click to advance, right-click to go back.
