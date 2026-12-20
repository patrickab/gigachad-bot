# `ts/visualize/client/sidebar-lib.ts`

The sidebar's pure logic: the file tree model of a graph document and the rows a set of open directories shows.

## Directory

- [`ts/visualize/client/`](../client.md)

## Imports

- [`ts/visualize/client-lib.ts`](../client-lib.ts.md)
- [`ts/visualize/types.ts`](../types.ts.md)

## Imported by

- [`ts/visualize/client/sidebar.ts`](sidebar.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TreeEntry`](#interface-TreeEntry) | interface | ×1 | ×1 |  | `ts/visualize/client/sidebar-lib.ts:13-19` |
| [`TreeRow`](#interface-TreeRow) | interface | ×1 | ×5 |  | `ts/visualize/client/sidebar-lib.ts:21-25` |
| [`buildTree`](#interface-buildTree) | function | ×1 | ×1 | The root entry of the graph's tree. | `ts/visualize/client/sidebar-lib.ts:28-41` |
| [`visibleRows`](#interface-visibleRows) | function | ×1 | ×1 | The rows shown: the root, then depth-first the children of every open directory. | `ts/visualize/client/sidebar-lib.ts:44-53` |

<a id="interface-TreeEntry"></a>

**`TreeEntry`** · `ts/visualize/client/sidebar-lib.ts:13-19` · interface · ×1 files · ×1 uses

```ts
export interface TreeEntry
```

<a id="interface-TreeRow"></a>

**`TreeRow`** · `ts/visualize/client/sidebar-lib.ts:21-25` · interface · ×1 files · ×5 uses

```ts
export interface TreeRow
```

<a id="interface-buildTree"></a>

**`buildTree`** · `ts/visualize/client/sidebar-lib.ts:28-41` · function · ×1 files · ×1 uses

```ts
export function buildTree(graph: MapGraph): TreeEntry
```

The root entry of the graph's tree.

<a id="interface-visibleRows"></a>

**`visibleRows`** · `ts/visualize/client/sidebar-lib.ts:44-53` · function · ×1 files · ×1 uses

```ts
export function visibleRows(root: TreeEntry, openIds: ReadonlySet<string>): TreeRow[]
```

The rows shown: the root, then depth-first the children of every open directory.
