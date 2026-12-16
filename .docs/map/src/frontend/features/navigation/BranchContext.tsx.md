# `src/frontend/features/navigation/BranchContext.tsx`

?

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../../lib/backend/resources.ts.md)
- [`src/frontend/lib/domain/histories.ts`](../../lib/domain/histories.ts.md)
- [`src/frontend/lib/resource.ts`](../../lib/resource.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](useDeleteChat.ts.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](useProjectActions.ts.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useBranchActions`](#interface-useBranchActions) | function | ×3 | ×3 |  | `src/frontend/features/navigation/BranchContext.tsx:115-117` |
| [`useBranches`](#interface-useBranches) | function | ×3 | ×5 |  | `src/frontend/features/navigation/BranchContext.tsx:111-113` |
| [`BranchProvider`](#interface-BranchProvider) | function | ×1 | ×2 | Owns chat history list and branch metadata. | `src/frontend/features/navigation/BranchContext.tsx:45-109` |
| [`isAncestorOf`](#interface-isAncestorOf) | function | ×1 | ×1 | Whether `file` is a strict ancestor of `activeFile` by walking `parent_id` links. Cycle-safe. | `src/frontend/features/navigation/BranchContext.tsx:129-143` |

<a id="interface-useBranchActions"></a>

**`useBranchActions`** · `src/frontend/features/navigation/BranchContext.tsx:115-117` · function · ×3 files · ×3 uses

```tsx
export function useBranchActions()
```

<a id="interface-useBranches"></a>

**`useBranches`** · `src/frontend/features/navigation/BranchContext.tsx:111-113` · function · ×3 files · ×5 uses

```tsx
export function useBranches()
```

<a id="interface-BranchProvider"></a>

**`BranchProvider`** · `src/frontend/features/navigation/BranchContext.tsx:45-109` · function · ×1 files · ×2 uses

```tsx
export function BranchProvider({ onFileClick, onHistoriesMoved, children }: {
  onFileClick: (file: string, qaIndex?: number) => void
  onHistoriesMoved?: (moves: ReadonlyMap<string, string>) => void
  children: ReactNode
})
```

Owns chat history list and branch metadata.

<a id="interface-isAncestorOf"></a>

**`isAncestorOf`** · `src/frontend/features/navigation/BranchContext.tsx:129-143` · function · ×1 files · ×1 uses

```tsx
export function isAncestorOf(activeFile: string | null | undefined, file: string, meta: Record<string, BranchMeta>, chatIdMap: ChatIdMap): boolean
```

Whether `file` is a strict ancestor of `activeFile` by walking `parent_id` links. Cycle-safe.
