# `src/frontend/features/navigation/useFileRename.ts`

?

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFileRename`](#interface-useFileRename) | function | ×2 | ×2 | Rename of sidebar files: project files (stored or on disk) and mounted files. Rejects with the reason, e.g. a taken… | `src/frontend/features/navigation/useFileRename.ts:20-29` |
| [`RenameTarget`](#interface-RenameTarget) | interface | ×0 | ×0 | The file a rename is about: `scope` is its project's slug, empty for a mounted file shown outside any project. | `src/frontend/features/navigation/useFileRename.ts:6-10` |

<a id="interface-useFileRename"></a>

**`useFileRename`** · `src/frontend/features/navigation/useFileRename.ts:20-29` · function · ×2 files · ×2 uses

```ts
export function useFileRename({ currentPath, onRenamed }: FileRenameOptions)
```

Rename of sidebar files: project files (stored or on disk) and mounted files. Rejects with the reason, e.g. a taken name.

<a id="interface-RenameTarget"></a>

**`RenameTarget`** · `src/frontend/features/navigation/useFileRename.ts:6-10` · interface · ×0 files · ×0 uses

```ts
export interface RenameTarget
```

The file a rename is about: `scope` is its project's slug, empty for a mounted file shown outside any project.
