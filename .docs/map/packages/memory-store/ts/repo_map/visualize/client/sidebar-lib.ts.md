# `packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts`

Turns a repository graph into the explorer sidebar's file tree and the rows visible for a set of open directories.

Consumes:
- Node ids as paths, a directory's ending in "/" and the root being "/"

Provides:
- A sorted tree: directories before files, each group by name in code-unit order
- Only the rows of open directories, so a tree of thousands of files stays cheap to show

Invariants:
- Every node's parent directory is a node of the same graph, and so is the root; otherwise building the tree throws
- No DOM access, so tests run without a browser

Facts:
- The root row is always shown and carries the repository's name

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client/sidebar.ts`](sidebar.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TreeEntry`](#interface-TreeEntry) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts:5-11` |
| [`TreeRow`](#interface-TreeRow) | interface | ×1 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts:13-17` |
| [`buildTree`](#interface-buildTree) | function | ×1 | ×1 | Answers the root; throws for a graph without one or with a node whose directory is missing. | `packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts:20-33` |
| [`visibleRows`](#interface-visibleRows) | function | ×1 | ×1 | The root, then depth-first the children of every open directory. | `packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts:36-45` |

<a id="interface-TreeEntry"></a>

**`TreeEntry`** · `packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts:5-11` · interface · ×1 files · ×1 uses

```ts
export interface TreeEntry
```

<a id="interface-TreeRow"></a>

**`TreeRow`** · `packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts:13-17` · interface · ×1 files · ×5 uses

```ts
export interface TreeRow
```

<a id="interface-buildTree"></a>

**`buildTree`** · `packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts:20-33` · function · ×1 files · ×1 uses

```ts
export function buildTree(graph: MapGraph): TreeEntry
```

Answers the root; throws for a graph without one or with a node whose directory is missing.

<a id="interface-visibleRows"></a>

**`visibleRows`** · `packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts:36-45` · function · ×1 files · ×1 uses

```ts
export function visibleRows(root: TreeEntry, openIds: ReadonlySet<string>): TreeRow[]
```

The root, then depth-first the children of every open directory.
