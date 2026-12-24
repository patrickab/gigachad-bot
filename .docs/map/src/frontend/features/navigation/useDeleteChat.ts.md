# `src/frontend/features/navigation/useDeleteChat.ts`

Deletes a chat together with all its branches, with time to undo.

Consumes:
- The branch context's cascade delete and the shared undo-delete scheduler

Provides:
- A stable delete function; the deletion reaches the backend only when the undo scheduler runs it

Invariants:
- The pending key is `history:<file>`: the sidebar tree hides rows by that exact key

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](BranchContext.tsx.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDeleteChat`](#interface-useDeleteChat) | function | ×2 | ×2 | Schedules an undoable delete of a chat together with its branches. | `src/frontend/features/navigation/useDeleteChat.ts:9-15` |

<a id="interface-useDeleteChat"></a>

**`useDeleteChat`** · `src/frontend/features/navigation/useDeleteChat.ts:9-15` · function · ×2 files · ×2 uses

```ts
export function useDeleteChat()
```

Schedules an undoable delete of a chat together with its branches.
