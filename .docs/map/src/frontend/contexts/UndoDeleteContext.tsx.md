# `src/frontend/contexts/UndoDeleteContext.tsx`

Lets the user undo a deletion for six seconds before it is carried out, with a notice at the screen's bottom.

Features hand their deletion here instead of running it at once. When the window closes the deletion is committed; if the backend refuses, the item is put back and the notice shows the reason.

Consumes:
- From the caller: the deletion to run, a label and optionally how to restore the item

Provides:
- A delayed, undoable deletion
- Whether a key is still being deleted, so its row can stay hidden

Invariants:
- Only one deletion is undoable at a time: scheduling another commits the current one immediately
- The restore callback runs on Undo and also when the commit fails

State:
- The undoable deletion in a ref, read synchronously; the notice and the commits in flight in React state

Facts:
- Hiding or leaving the page commits the pending deletion rather than dropping it
- A caller either hides its row while the key is pending or removes it optimistically and passes a restore

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../hooks/useRequiredContext.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../app/_components/App.tsx.md)
- [`src/frontend/app/share/page.tsx`](../app/share/page.tsx.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](../features/navigation/useDeleteChat.ts.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](../features/navigation/useProjectActions.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../features/settings/PromptEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUndoDelete`](#interface-useUndoDelete) | function | ×11 | ×11 | The app's undoable-deletion API; must be rendered under `UndoDeleteProvider`. | `src/frontend/contexts/UndoDeleteContext.tsx:99-101` |
| [`UndoDeleteProvider`](#interface-UndoDeleteProvider) | function | ×2 | ×4 | Owns the single undoable deletion and renders its notice (Undo, progress, or the refusal). | `src/frontend/contexts/UndoDeleteContext.tsx:26-96` |

<a id="interface-useUndoDelete"></a>

**`useUndoDelete`** · `src/frontend/contexts/UndoDeleteContext.tsx:99-101` · function · ×11 files · ×11 uses

```tsx
export function useUndoDelete(): UndoDeleteContextValue
```

The app's undoable-deletion API; must be rendered under `UndoDeleteProvider`.

<a id="interface-UndoDeleteProvider"></a>

**`UndoDeleteProvider`** · `src/frontend/contexts/UndoDeleteContext.tsx:26-96` · function · ×2 files · ×4 uses

```tsx
export function UndoDeleteProvider({ children }: { children: ReactNode })
```

Owns the single undoable deletion and renders its notice (Undo, progress, or the refusal).
