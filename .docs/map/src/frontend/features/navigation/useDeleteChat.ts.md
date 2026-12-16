# `src/frontend/features/navigation/useDeleteChat.ts`

?

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](BranchContext.tsx.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)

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
