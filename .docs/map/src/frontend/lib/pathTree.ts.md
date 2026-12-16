# `src/frontend/lib/pathTree.ts`

Compressed path-prefix tree over path segments, for browsing flat filepaths as directories. Chains of directories with…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/paths.ts`](paths.ts.md)

## Imported by

- [`src/frontend/features/editor/FileViewer.tsx`](../features/editor/FileViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PathTreeNode`](#interface-PathTreeNode) | interface | ×1 | ×3 |  | `src/frontend/lib/pathTree.ts:9-16` |
| [`buildPathTree`](#interface-buildPathTree) | function | ×1 | ×1 | `paths` are file paths split on "/". Each file lands in its parent directory node. Returns the collapsed root. | `src/frontend/lib/pathTree.ts:39-59` |
| [`relativeName`](#interface-relativeName) | function | ×1 | ×2 | Display label of *childPath* relative to its parent directory *parentPath*. | `src/frontend/lib/pathTree.ts:62-67` |

<a id="interface-PathTreeNode"></a>

**`PathTreeNode`** · `src/frontend/lib/pathTree.ts:9-16` · interface · ×1 files · ×3 uses

```ts
export interface PathTreeNode
```

<a id="interface-buildPathTree"></a>

**`buildPathTree`** · `src/frontend/lib/pathTree.ts:39-59` · function · ×1 files · ×1 uses

```ts
export function buildPathTree(paths: string[]): PathTreeNode
```

`paths` are file paths split on "/". Each file lands in its parent directory node. Returns the collapsed root.

<a id="interface-relativeName"></a>

**`relativeName`** · `src/frontend/lib/pathTree.ts:62-67` · function · ×1 files · ×2 uses

```ts
export function relativeName(parentPath: string, childPath: string): string
```

Display label of *childPath* relative to its parent directory *parentPath*.
