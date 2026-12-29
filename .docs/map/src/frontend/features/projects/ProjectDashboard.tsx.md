# `src/frontend/features/projects/ProjectDashboard.tsx`

A project's kanban board in a floating window: add, move and delete cards in Backlog, Doing and Done.

Consumes:
- The project's board and its card calls from the backend
- The app-wide undo for deletions, which delays the actual delete

Provides:
- Moving cards by dragging, by click to the next column and by right-click to the previous one, both cycling

Invariants:
- The board must be remounted per project through its `key`, else a late answer lands on another project's board
- The loading window and the loaded board's window share one React key, so the project fills the same window instead of opening another

State:
- The board, its loading state and the load error in component state

Facts:
- The board is read on every opening; until then the window shows a loading placeholder
- A board that fails to load shows the reason with a retry in the window
- A move shows at once; a failed one puts the card back and shows the reason, below the columns so that its appearing moves no card
- A successful move clears that reason only if no move was refused while it ran, so a move started before the refusal leaves it shown
- A card waiting for its undoable delete is hidden but still exists on the backend
- Entering and leaving a column while dragging is counted, because child elements fire leave events
- A failed add keeps the dialog open with the typed text and shows the reason

## Directory

- [`src/frontend/features/projects/`](../projects.md)

## Imports

- [`src/frontend/components/ui/BoardColumn.tsx`](../../components/ui/BoardColumn.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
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
| [`ProjectDashboard`](#interface-ProjectDashboard) | function | ×0 | ×0 |  | `src/frontend/features/projects/ProjectDashboard.tsx:158-305` |

<a id="interface-ProjectDashboard"></a>

**`ProjectDashboard`** · `src/frontend/features/projects/ProjectDashboard.tsx:158-305` · function · ×0 files · ×0 uses

```tsx
export function ProjectDashboard({ slug, onClose }: { slug: string; onClose: () => void })
```
