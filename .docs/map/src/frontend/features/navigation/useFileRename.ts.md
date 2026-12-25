# `src/frontend/features/navigation/useFileRename.ts`

Renames a file from its sidebar row, whether it belongs to a project or lies in a mounted folder.

Consumes:
- The data layer's document rename, which updates references, announces moved files and re-reads the lists
- A lookup for the file's present path, since opening a stored file can move it to disk after the row was drawn

Provides:
- A rename that rejects with the reason, e.g. a taken name, for the row to show

Facts:
- An empty scope means a file shown inside a folder on disk: a mounted folder or a project's LaTeX folder

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFileRename`](#interface-useFileRename) | function | ×2 | ×2 | Rename of sidebar files: project files (stored or on disk) and mounted files. Rejects with the reason, e.g. a taken… | `src/frontend/features/navigation/useFileRename.ts:20-25` |
| [`RenameTarget`](#interface-RenameTarget) | interface | ×0 | ×0 | The file a rename is about: `scope` is its project's slug, empty for a mounted file shown outside any project. | `src/frontend/features/navigation/useFileRename.ts:9-13` |

<a id="interface-useFileRename"></a>

**`useFileRename`** · `src/frontend/features/navigation/useFileRename.ts:20-25` · function · ×2 files · ×2 uses

```ts
export function useFileRename(currentPath: (target: RenameTarget) => string)
```

Rename of sidebar files: project files (stored or on disk) and mounted files. Rejects with the reason, e.g. a taken name.

`currentPath` answers the path a target has now, when opening it moved the file since the row showed it.

<a id="interface-RenameTarget"></a>

**`RenameTarget`** · `src/frontend/features/navigation/useFileRename.ts:9-13` · interface · ×0 files · ×0 uses

```ts
export interface RenameTarget
```

The file a rename is about: `scope` is its project's slug, empty for a mounted file shown outside any project.
