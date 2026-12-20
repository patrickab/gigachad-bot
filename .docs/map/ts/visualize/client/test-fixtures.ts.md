# `ts/visualize/client/test-fixtures.ts`

Graph nodes, a small graph and a note shared by the tests of the viewer's pure browser logic; never bundled.

## Directory

- [`ts/visualize/client/`](../client.md)

## Imports

- [`ts/index.ts`](../../index.ts.md)
- [`ts/visualize/types.ts`](../types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`baseGraph`](#interface-baseGraph) | constant | ×0 | ×0 |  | `ts/visualize/client/test-fixtures.ts:15-24` |
| [`directoryNode`](#interface-directoryNode) | function | ×0 | ×0 |  | `ts/visualize/client/test-fixtures.ts:10-13` |
| [`fileNode`](#interface-fileNode) | function | ×0 | ×0 |  | `ts/visualize/client/test-fixtures.ts:5-8` |
| [`note`](#interface-note) | constant | ×0 | ×0 |  | `ts/visualize/client/test-fixtures.ts:34-45` |
| [`withEdges`](#interface-withEdges) | function | ×0 | ×0 |  | `ts/visualize/client/test-fixtures.ts:30-32` |
| [`withNodes`](#interface-withNodes) | function | ×0 | ×0 |  | `ts/visualize/client/test-fixtures.ts:26-28` |

<a id="interface-baseGraph"></a>

**`baseGraph`** · `ts/visualize/client/test-fixtures.ts:15-24` · constant · ×0 files · ×0 uses

```ts
export const baseGraph: MapGraph
```

<a id="interface-directoryNode"></a>

**`directoryNode`** · `ts/visualize/client/test-fixtures.ts:10-13` · function · ×0 files · ×0 uses

```ts
export function directoryNode(path: string, overview: Overview | null = null): DirectoryNode
```

<a id="interface-fileNode"></a>

**`fileNode`** · `ts/visualize/client/test-fixtures.ts:5-8` · function · ×0 files · ×0 uses

```ts
export function fileNode(path: string, overrides: Partial<FileNode> = {}): FileNode
```

<a id="interface-note"></a>

**`note`** · `ts/visualize/client/test-fixtures.ts:34-45` · constant · ×0 files · ×0 uses

```ts
export const note: FileNote
```

<a id="interface-withEdges"></a>

**`withEdges`** · `ts/visualize/client/test-fixtures.ts:30-32` · function · ×0 files · ×0 uses

```ts
export function withEdges(edges: MapEdge[]): MapGraph
```

<a id="interface-withNodes"></a>

**`withNodes`** · `ts/visualize/client/test-fixtures.ts:26-28` · function · ×0 files · ×0 uses

```ts
export function withNodes(nodes: MapNode[]): MapGraph
```
