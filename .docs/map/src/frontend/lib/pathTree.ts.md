# `src/frontend/lib/pathTree.ts`

Turns a flat list of file paths into a folder tree that opens where the paths first branch

Folders that hold no files and only one subfolder are merged into that subfolder, so a list of deep paths can be browsed without clicking through empty levels.

Provides:
- A collapsed tree with full paths on every node
- A folder's label relative to its parent, which can span several merged levels

Facts:
- The root itself collapses too, so the returned node can be a deep folder
- Folders and files keep the order of the input; nothing is sorted

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/paths.ts`](paths.ts.md)

## Imported by

- [`src/frontend/features/editor/FileViewer.tsx`](../features/editor/FileViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PathTreeNode`](#interface-PathTreeNode) | interface | ×1 | ×3 |  | `src/frontend/lib/pathTree.ts:5-10` |
| [`buildPathTree`](#interface-buildPathTree) | function | ×1 | ×1 |  | `src/frontend/lib/pathTree.ts:30-50` |
| [`relativeName`](#interface-relativeName) | function | ×1 | ×2 | Label of `childPath` within `parentPath`, its base name when it does not lie below it. | `src/frontend/lib/pathTree.ts:53-58` |

<a id="interface-PathTreeNode"></a>

**`PathTreeNode`** · `src/frontend/lib/pathTree.ts:5-10` · interface · ×1 files · ×3 uses

```ts
export interface PathTreeNode
```

<a id="interface-buildPathTree"></a>

**`buildPathTree`** · `src/frontend/lib/pathTree.ts:30-50` · function · ×1 files · ×1 uses

```ts
export function buildPathTree(paths: string[]): PathTreeNode
```

<a id="interface-relativeName"></a>

**`relativeName`** · `src/frontend/lib/pathTree.ts:53-58` · function · ×1 files · ×2 uses

```ts
export function relativeName(parentPath: string, childPath: string): string
```

Label of `childPath` within `parentPath`, its base name when it does not lie below it.
