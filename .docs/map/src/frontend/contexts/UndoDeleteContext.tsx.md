# `src/frontend/contexts/UndoDeleteContext.tsx`

Lets the user undo a deletion or dismissal for six seconds before it is carried out, with a notice on screen.

Features hand their removal here instead of running it at once. When the window closes it is committed; if the backend refuses, the item is put back and the notice shows the reason.

Consumes:
- From the caller: the removal to run, its key or keys, a label and optionally how to restore the item and how the notice words it

Provides:
- A delayed, undoable removal of one or several keys together
- Whether a key is still being removed, so its row can stay hidden

Invariants:
- Only one removal is undoable at a time: scheduling another commits the current one immediately
- The restore callback runs on Undo and also when the commit fails

State:
- The undoable removal in a ref, read synchronously; the notice and the commits in flight in React state

Facts:
- Hiding or leaving the page commits the pending removal rather than dropping it
- A caller either hides its row while the key is pending or removes it optimistically and passes a restore
- A removal outlives the view that scheduled it, so its commit must not rely on that view being mounted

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
- [`src/frontend/features/pi/findings/FindingActions.tsx`](../features/pi/findings/FindingActions.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../features/settings/PromptEditor.tsx.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](../features/zettelkasten/useZettelkasten.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUndoDelete`](#interface-useUndoDelete) | function | ×14 | ×14 | The app's undoable-deletion API; must be rendered under `UndoDeleteProvider`. | `src/frontend/contexts/UndoDeleteContext.tsx:108-110` |
| [`UndoDeleteProvider`](#interface-UndoDeleteProvider) | function | ×2 | ×4 | Owns the single undoable deletion and renders its notice (Undo, progress, or the refusal). | `src/frontend/contexts/UndoDeleteContext.tsx:34-105` |
| [`DISMISSAL_WORDING`](#interface-DISMISSAL_WORDING) | constant | ×1 | ×1 |  | `src/frontend/contexts/UndoDeleteContext.tsx:15` |

<a id="interface-useUndoDelete"></a>

**`useUndoDelete`** · `src/frontend/contexts/UndoDeleteContext.tsx:108-110` · function · ×14 files · ×14 uses

```tsx
export function useUndoDelete(): UndoDeleteContextValue
```

The app's undoable-deletion API; must be rendered under `UndoDeleteProvider`.

<a id="interface-UndoDeleteProvider"></a>

**`UndoDeleteProvider`** · `src/frontend/contexts/UndoDeleteContext.tsx:34-105` · function · ×2 files · ×4 uses

```tsx
export function UndoDeleteProvider({ children }: { children: ReactNode })
```

Owns the single undoable deletion and renders its notice (Undo, progress, or the refusal).

<a id="interface-DISMISSAL_WORDING"></a>

**`DISMISSAL_WORDING`** · `src/frontend/contexts/UndoDeleteContext.tsx:15` · constant · ×1 files · ×1 uses

```tsx
export const DISMISSAL_WORDING: RemovalWording
```
