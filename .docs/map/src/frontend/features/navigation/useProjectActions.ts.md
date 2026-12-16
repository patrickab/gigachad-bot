# `src/frontend/features/navigation/useProjectActions.ts`

?

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](BranchContext.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useProjectActions`](#interface-useProjectActions) | function | ×2 | ×2 | Rename, archive and delete of sidebar projects. `renameProjectTo` rejects with the reason, e.g. a taken name. | `src/frontend/features/navigation/useProjectActions.ts:10-31` |

<a id="interface-useProjectActions"></a>

**`useProjectActions`** · `src/frontend/features/navigation/useProjectActions.ts:10-31` · function · ×2 files · ×2 uses

```ts
export function useProjectActions(onProjectRenamed?: (oldSlug: string, newSlug: string) => void)
```

Rename, archive and delete of sidebar projects. `renameProjectTo` rejects with the reason, e.g. a taken name.
