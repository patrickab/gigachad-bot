# `src/frontend/contexts/UndoDeleteContext.tsx`

?

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../hooks/useRequiredContext.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../app/_components/App.tsx.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../features/learn/LearnSidebar.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](../features/navigation/useDeleteChat.ts.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](../features/navigation/useProjectActions.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../features/settings/PromptEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUndoDelete`](#interface-useUndoDelete) | function | ×12 | ×12 | The app's undoable-deletion API; must be rendered under `UndoDeleteProvider`. | `src/frontend/contexts/UndoDeleteContext.tsx:99-101` |
| [`UndoDeleteProvider`](#interface-UndoDeleteProvider) | function | ×1 | ×2 | Owns the single undoable deletion and renders its notice (Undo, progress, or the refusal). | `src/frontend/contexts/UndoDeleteContext.tsx:26-96` |

<a id="interface-useUndoDelete"></a>

**`useUndoDelete`** · `src/frontend/contexts/UndoDeleteContext.tsx:99-101` · function · ×12 files · ×12 uses

```tsx
export function useUndoDelete(): UndoDeleteContextValue
```

The app's undoable-deletion API; must be rendered under `UndoDeleteProvider`.

<a id="interface-UndoDeleteProvider"></a>

**`UndoDeleteProvider`** · `src/frontend/contexts/UndoDeleteContext.tsx:26-96` · function · ×1 files · ×2 uses

```tsx
export function UndoDeleteProvider({ children }: { children: ReactNode })
```

Owns the single undoable deletion and renders its notice (Undo, progress, or the refusal).
