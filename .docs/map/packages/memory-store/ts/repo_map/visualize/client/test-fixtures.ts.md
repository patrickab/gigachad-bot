# `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts`

Sample graph nodes, a small graph and a file note for the tests of the explorer's browser logic.

Consumes:
- The graph and note types, which the samples must keep matching

Provides:
- Builders for file and directory nodes that follow the id convention, and a three-node base graph to vary

Facts:
- Never part of the browser bundle
- Replacing nodes or edges of the base graph does not adjust the other list, so a test can hold edges to missing nodes

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)
- [`src/frontend/lib/repo-map/nodes.ts`](../../../../../../src/frontend/lib/repo-map/nodes.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`baseGraph`](#interface-baseGraph) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:15-25` |
| [`directoryNode`](#interface-directoryNode) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:10-13` |
| [`fileNode`](#interface-fileNode) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:6-8` |
| [`note`](#interface-note) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:35-46` |
| [`withEdges`](#interface-withEdges) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:31-33` |
| [`withNodes`](#interface-withNodes) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:27-29` |

<a id="interface-baseGraph"></a>

**`baseGraph`** · `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:15-25` · constant · ×0 files · ×0 uses

```ts
export const baseGraph: MapGraph
```

<a id="interface-directoryNode"></a>

**`directoryNode`** · `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:10-13` · function · ×0 files · ×0 uses

```ts
export function directoryNode(path: string): DirectoryNode
```

<a id="interface-fileNode"></a>

**`fileNode`** · `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:6-8` · function · ×0 files · ×0 uses

```ts
export function fileNode(path: string, overrides: Partial<FileNode> = {}): FileNode
```

<a id="interface-note"></a>

**`note`** · `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:35-46` · constant · ×0 files · ×0 uses

```ts
export const note: FileNote
```

<a id="interface-withEdges"></a>

**`withEdges`** · `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:31-33` · function · ×0 files · ×0 uses

```ts
export function withEdges(edges: MapEdge[]): MapGraph
```

<a id="interface-withNodes"></a>

**`withNodes`** · `packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts:27-29` · function · ×0 files · ×0 uses

```ts
export function withNodes(nodes: MapNode[]): MapGraph
```
