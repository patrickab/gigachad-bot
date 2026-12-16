# `src/frontend/features/navigation/useWorktrees.tsx`

?

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/WorktreesIcon.tsx`](../../components/ui/WorktreesIcon.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/hooks/useStoredJson.ts`](../../hooks/useStoredJson.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../../lib/backend/resources.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/resource.ts`](../../lib/resource.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/useCodeMounts.ts`](useCodeMounts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useWorktrees`](#interface-useWorktrees) | function | ×1 | ×1 | Worktrees of every clone mount: which one each mount shows, and its sidebar "Worktrees" folder. Every tab shares the… | `src/frontend/features/navigation/useWorktrees.tsx:63-186` |

<a id="interface-useWorktrees"></a>

**`useWorktrees`** · `src/frontend/features/navigation/useWorktrees.tsx:63-186` · function · ×1 files · ×1 uses

```tsx
export function useWorktrees(mounts: string[])
```

Worktrees of every clone mount: which one each mount shows, and its sidebar "Worktrees" folder. Every tab shares the lists.
