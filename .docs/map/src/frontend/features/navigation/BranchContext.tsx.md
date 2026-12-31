# `src/frontend/features/navigation/BranchContext.tsx`

Shares the saved chats, how they branch from each other, and the actions that branch, merge, move and delete them.

A chat can be branched at any question into a child chat; this provider holds that genealogy for the sidebar and chat surfaces. It reads the shared chat history list and refreshes it after every change it makes on the backend.

Consumes:
- The shared chat histories resource: file list plus per-file branch metadata (chat id, parent id, children, question count, whether the parent has diverged)
- Backend calls for branching, merging, moving and cascade deletion
- The owner's callback for opening a chat file, and one for telling open tabs that chats moved

Provides:
- Root chats only in the visible file list; branches are reached through their parent's metadata
- Actions except the move in a separate context whose value stays stable across history refreshes, so action-only consumers do not re-render
- After a move, a map of every old path to its new path as the backend answers it, descendants included
- Cycle-safe answers to whether one chat was branched off another, and which chat a branch comes from first

Invariants:
- Every mutating action refreshes the histories resource before it resolves
- Parent links are chat ids, not filenames: resolving them always goes through the chat id index
- A move tells the owner the new paths before the histories are read again: until then an open chat saves to its old path

State:
- None of its own: the list lives in the shared histories resource

Facts:
- An older backend that still runs answers only the moved chat's new path, which is then the whole map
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
| [`useBranchActions`](#interface-useBranchActions) | function | ×3 | ×3 |  | `src/frontend/features/navigation/BranchContext.tsx:106-108` |
| [`useBranches`](#interface-useBranches) | function | ×3 | ×6 |  | `src/frontend/features/navigation/BranchContext.tsx:102-104` |
| [`BranchProvider`](#interface-BranchProvider) | function | ×1 | ×2 |  | `src/frontend/features/navigation/BranchContext.tsx:40-100` |
| [`isAncestorOf`](#interface-isAncestorOf) | function | ×1 | ×1 | Whether the chat `descendant` was branched off `ancestor`, directly or through other branches. False for the chat… | `src/frontend/features/navigation/BranchContext.tsx:131-144` |
| [`rootChatOf`](#interface-rootChatOf) | function | ×1 | ×1 | The chat that `file` was branched off first, through any number of branches; `file` itself when it is no branch. | `src/frontend/features/navigation/BranchContext.tsx:119-128` |

<a id="interface-useBranchActions"></a>

**`useBranchActions`** · `src/frontend/features/navigation/BranchContext.tsx:106-108` · function · ×3 files · ×3 uses

```tsx
export function useBranchActions()
```

<a id="interface-useBranches"></a>

**`useBranches`** · `src/frontend/features/navigation/BranchContext.tsx:102-104` · function · ×3 files · ×6 uses

```tsx
export function useBranches()
```

<a id="interface-BranchProvider"></a>

**`BranchProvider`** · `src/frontend/features/navigation/BranchContext.tsx:40-100` · function · ×1 files · ×2 uses

```tsx
export function BranchProvider({ onFileClick, onHistoriesMoved, children }: {
  onFileClick: (file: string, qaIndex?: number) => void
  onHistoriesMoved?: (newPathByOldPath: ReadonlyMap<string, string>) => void
  children: ReactNode
})
```

<a id="interface-isAncestorOf"></a>

**`isAncestorOf`** · `src/frontend/features/navigation/BranchContext.tsx:131-144` · function · ×1 files · ×1 uses

```tsx
export function isAncestorOf(ancestor: string, descendant: string, meta: Record<string, BranchMeta>, pathByChatId: PathByChatId): boolean
```

Whether the chat `descendant` was branched off `ancestor`, directly or through other branches. False for the chat itself.

<a id="interface-rootChatOf"></a>

**`rootChatOf`** · `src/frontend/features/navigation/BranchContext.tsx:119-128` · function · ×1 files · ×1 uses

```tsx
export function rootChatOf(file: string, meta: Record<string, BranchMeta>, pathByChatId: PathByChatId): string
```

The chat that `file` was branched off first, through any number of branches; `file` itself when it is no branch.
