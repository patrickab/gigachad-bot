# `src/frontend/lib/repo-map/sidebar-lib.ts`

The file tree of a graph and the rows it shows for a set of open directories.

## Directory

- [`src/frontend/lib/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/lib/repo-map/nodes.ts`](nodes.ts.md)
- [`src/frontend/lib/repo-map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client/sidebar.ts`](../../../../packages/memory-store/ts/repo_map/visualize/client/sidebar.ts.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../../features/pi/repo-map/RepoMapSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TreeEntry`](#interface-TreeEntry) | interface | ×2 | ×2 |  | `src/frontend/lib/repo-map/sidebar-lib.ts:5-11` |
| [`buildTree`](#interface-buildTree) | function | ×2 | ×2 | Answers the root; throws for a graph without one or with a node whose directory is missing. | `src/frontend/lib/repo-map/sidebar-lib.ts:20-33` |
| [`TreeRow`](#interface-TreeRow) | interface | ×1 | ×5 |  | `src/frontend/lib/repo-map/sidebar-lib.ts:13-17` |
| [`visibleRows`](#interface-visibleRows) | function | ×1 | ×1 | The root, then depth-first the children of every open directory. | `src/frontend/lib/repo-map/sidebar-lib.ts:36-45` |

<a id="interface-TreeEntry"></a>

**`TreeEntry`** · `src/frontend/lib/repo-map/sidebar-lib.ts:5-11` · interface · ×2 files · ×2 uses

```ts
export interface TreeEntry
```

<a id="interface-buildTree"></a>

**`buildTree`** · `src/frontend/lib/repo-map/sidebar-lib.ts:20-33` · function · ×2 files · ×2 uses

```ts
export function buildTree(graph: MapGraph): TreeEntry
```

Answers the root; throws for a graph without one or with a node whose directory is missing.

<a id="interface-TreeRow"></a>

**`TreeRow`** · `src/frontend/lib/repo-map/sidebar-lib.ts:13-17` · interface · ×1 files · ×5 uses

```ts
export interface TreeRow
```

<a id="interface-visibleRows"></a>

**`visibleRows`** · `src/frontend/lib/repo-map/sidebar-lib.ts:36-45` · function · ×1 files · ×1 uses

```ts
export function visibleRows(root: TreeEntry, openIds: ReadonlySet<string>): TreeRow[]
```

The root, then depth-first the children of every open directory.
