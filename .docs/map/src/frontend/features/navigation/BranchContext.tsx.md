# `src/frontend/features/navigation/BranchContext.tsx`

Shares the saved chats, how they branch from each other, and the actions that branch, merge, move and delete them.

A chat can be branched at any question into a child chat; this provider holds that genealogy for the sidebar and chat surfaces. It reads the shared chat history list and refreshes it after every change it makes on the backend.

Consumes:
- The shared chat histories resource: file list plus per-file branch metadata (chat id, parent id, children, question count)
- Backend calls for branching, merging, moving and cascade deletion
- The owner's callback for opening a chat file, and one for telling open tabs that chats moved

Provides:
- Root chats only in the visible file list; branches are reached through their parent's metadata
- Actions except the move in a separate context whose value stays stable across history refreshes, so action-only consumers do not re-render
- After a move, a map of every old path to its new path, descendants included
- A cycle-safe check whether one chat is an ancestor of another

Invariants:
- Every mutating action refreshes the histories resource before it resolves
- Parent links are chat ids, not filenames: resolving them always goes through the chat id index

State:
- None of its own: the list lives in the shared histories resource

Facts:
- The backend carries a root chat's descendant branches along on a move and renames on collision, so new paths are found by comparing chat ids before and after, not computed from the target folder
- Histories count as loading only while there is neither a value nor an error

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/histories.ts`](../../lib/domain/histories.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](useDeleteChat.ts.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](useProjectActions.ts.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useBranchActions`](#interface-useBranchActions) | function | ×3 | ×3 |  | `src/frontend/features/navigation/BranchContext.tsx:112-114` |
| [`useBranches`](#interface-useBranches) | function | ×3 | ×5 |  | `src/frontend/features/navigation/BranchContext.tsx:108-110` |
| [`BranchProvider`](#interface-BranchProvider) | function | ×1 | ×2 | Owns chat history list and branch metadata. | `src/frontend/features/navigation/BranchContext.tsx:42-106` |
| [`isAncestorOf`](#interface-isAncestorOf) | function | ×1 | ×1 | Whether `file` is a strict ancestor of `activeFile` by walking `parent_id` links. Cycle-safe. | `src/frontend/features/navigation/BranchContext.tsx:126-140` |

<a id="interface-useBranchActions"></a>

**`useBranchActions`** · `src/frontend/features/navigation/BranchContext.tsx:112-114` · function · ×3 files · ×3 uses

```tsx
export function useBranchActions()
```

<a id="interface-useBranches"></a>

**`useBranches`** · `src/frontend/features/navigation/BranchContext.tsx:108-110` · function · ×3 files · ×5 uses

```tsx
export function useBranches()
```

<a id="interface-BranchProvider"></a>

**`BranchProvider`** · `src/frontend/features/navigation/BranchContext.tsx:42-106` · function · ×1 files · ×2 uses

```tsx
export function BranchProvider({ onFileClick, onHistoriesMoved, children }: {
  onFileClick: (file: string, qaIndex?: number) => void
  onHistoriesMoved?: (moves: ReadonlyMap<string, string>) => void
  children: ReactNode
})
```

Owns chat history list and branch metadata.

<a id="interface-isAncestorOf"></a>

**`isAncestorOf`** · `src/frontend/features/navigation/BranchContext.tsx:126-140` · function · ×1 files · ×1 uses

```tsx
export function isAncestorOf(activeFile: string | null | undefined, file: string, meta: Record<string, BranchMeta>, chatIdMap: ChatIdMap): boolean
```

Whether `file` is a strict ancestor of `activeFile` by walking `parent_id` links. Cycle-safe.
