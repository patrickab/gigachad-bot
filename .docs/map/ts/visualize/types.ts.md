# `ts/visualize/types.ts`

Shapes of the viewer's graph document, static copy document and asset bundle.

Types only, and repo-map types imported only as types, because the browser bundle imports this file.

Consumes:
- DirectoryView, FileState, FileView, KnownRepository (types from ts/index.ts)

Provides:
- MapGraph, MapNode (FileNode | DirectoryNode), MapEdge
- StaticDocument, ViewerAssets

Invariants:
- Node ids: a file's path; a directory's path plus `/`; the root is `/`; unique in the document
- A directory is never in state `check`
- Nodes are sorted by id; edges by kind, source, target

## Directory

- [`ts/visualize/`](../visualize.md)

## Imports

- [`ts/index.ts`](../index.ts.md)

## Imported by

- [`ts/visualize/assets.ts`](assets.ts.md)
- [`ts/visualize/client-lib.ts`](client-lib.ts.md)
- [`ts/visualize/client.ts`](client.ts.md)
- [`ts/visualize/export.ts`](export.ts.md)
- [`ts/visualize/graph.ts`](graph.ts.md)
- [`ts/visualize/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MapGraph`](#interface-MapGraph) | interface | ×3 | ×10 |  | `ts/visualize/types.ts:43-52` |
| [`MapNode`](#interface-MapNode) | type | ×3 | ×6 |  | `ts/visualize/types.ts:34` |
| [`ViewerAssets`](#interface-ViewerAssets) | interface | ×3 | ×5 | Everything the server serves and the static copy holds, besides the document; plain text, read once. | `ts/visualize/types.ts:65-75` |
| [`DirectoryNode`](#interface-DirectoryNode) | interface | ×2 | ×2 |  | `ts/visualize/types.ts:28-32` |
| [`FileNode`](#interface-FileNode) | interface | ×2 | ×3 |  | `ts/visualize/types.ts:22-26` |
| [`MapEdge`](#interface-MapEdge) | interface | ×2 | ×5 |  | `ts/visualize/types.ts:36-41` |
| [`StaticDocument`](#interface-StaticDocument) | interface | ×2 | ×4 | What a static copy holds in place of the server's answers. | `ts/visualize/types.ts:55-62` |

<a id="interface-MapGraph"></a>

**`MapGraph`** · `ts/visualize/types.ts:43-52` · interface · ×3 files · ×10 uses

```ts
export interface MapGraph
```

<a id="interface-MapNode"></a>

**`MapNode`** · `ts/visualize/types.ts:34` · type · ×3 files · ×6 uses

```ts
export type MapNode
```

<a id="interface-ViewerAssets"></a>

**`ViewerAssets`** · `ts/visualize/types.ts:65-75` · interface · ×3 files · ×5 uses

```ts
export interface ViewerAssets
```

Everything the server serves and the static copy holds, besides the document; plain text, read once.

<a id="interface-DirectoryNode"></a>

**`DirectoryNode`** · `ts/visualize/types.ts:28-32` · interface · ×2 files · ×2 uses

```ts
export interface DirectoryNode extends NodeBase
```

<a id="interface-FileNode"></a>

**`FileNode`** · `ts/visualize/types.ts:22-26` · interface · ×2 files · ×3 uses

```ts
export interface FileNode extends NodeBase
```

<a id="interface-MapEdge"></a>

**`MapEdge`** · `ts/visualize/types.ts:36-41` · interface · ×2 files · ×5 uses

```ts
export interface MapEdge
```

<a id="interface-StaticDocument"></a>

**`StaticDocument`** · `ts/visualize/types.ts:55-62` · interface · ×2 files · ×4 uses

```ts
export interface StaticDocument
```

What a static copy holds in place of the server's answers.
