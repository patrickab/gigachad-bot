# `src/frontend/features/navigation/useDeleteChat.ts`

Deletes a chat together with all its branches, with time to undo.

Consumes:
- The branch context's cascade delete, which answers with the history files it deleted
- The shared undo-delete scheduler
- The message box's draft store, to drop what was left unsent in a deleted chat

Provides:
- A stable delete function; the deletion reaches the backend only when the undo scheduler runs it
- The unsent desktop drafts of the chat and its branches (text, chips, attachments, comments) are dropped once the backend has deleted them, so an undone or failed delete keeps them

Invariants:
- The pending key is `history:<file>`: the sidebar tree hides rows by that exact key

Facts:
- The draft key of a saved chat is built from its history file and the project slug read from it, so no tab is needed

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](BranchContext.tsx.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDeleteChat`](#interface-useDeleteChat) | function | ×2 | ×2 |  | `src/frontend/features/navigation/useDeleteChat.ts:17-26` |

<a id="interface-useDeleteChat"></a>

**`useDeleteChat`** · `src/frontend/features/navigation/useDeleteChat.ts:17-26` · function · ×2 files · ×2 uses

```ts
export function useDeleteChat()
```
