# `ts/visualize/types.ts`

Shapes of the viewer's documents: graph, node page, search index, static copy document and asset bundle.

Types only, and repo-map types imported only as types, because the browser bundle imports this file.

Consumes:
- DirectoryMapView, DirectoryView, FileMapView, FileState, FileView, KnownRepository (types from ts/index.ts)

Provides:
- MapGraph, MapNode (FileNode | DirectoryNode), MapEdge
- NodePage, SearchEntry, SearchIndex (contract explorer-api)
- StaticDocument (with pages and searchIndexes), ViewerAssets

Invariants:
- Node ids: a file's path; a directory's path plus `/`; the root is `/`; unique in the document
- A directory is never in state `check`
- Nodes are sorted by id; edges by kind, source, target; search entries by id

## Directory

- [`ts/visualize/`](../visualize.md)

## Imports

- [`ts/index.ts`](../index.ts.md)

## Imported by

- [`ts/visualize/assets.ts`](assets.ts.md)
- [`ts/visualize/client-lib.ts`](client-lib.ts.md)
- [`ts/visualize/client/app.ts`](client/app.ts.md)
- [`ts/visualize/client/canvas-lib.ts`](client/canvas-lib.ts.md)
- [`ts/visualize/client/canvas.ts`](client/canvas.ts.md)
- [`ts/visualize/client/data.ts`](client/data.ts.md)
- [`ts/visualize/client/palette-lib.ts`](client/palette-lib.ts.md)
- [`ts/visualize/client/palette.ts`](client/palette.ts.md)
- [`ts/visualize/client/sidebar-lib.ts`](client/sidebar-lib.ts.md)
- [`ts/visualize/client/test-fixtures.ts`](client/test-fixtures.ts.md)
- [`ts/visualize/client/wiki-lib.ts`](client/wiki-lib.ts.md)
- [`ts/visualize/client/wiki.ts`](client/wiki.ts.md)
- [`ts/visualize/export.ts`](export.ts.md)
- [`ts/visualize/graph.ts`](graph.ts.md)
- [`ts/visualize/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MapGraph`](#interface-MapGraph) | interface | ×9 | ×20 |  | `ts/visualize/types.ts:46-55` |
| [`MapNode`](#interface-MapNode) | type | ×6 | ×16 |  | `ts/visualize/types.ts:37` |
| [`DirectoryNode`](#interface-DirectoryNode) | interface | ×3 | ×3 |  | `ts/visualize/types.ts:31-35` |
| [`FileNode`](#interface-FileNode) | interface | ×3 | ×5 |  | `ts/visualize/types.ts:23-29` |
| [`NodePage`](#interface-NodePage) | type | ×3 | ×11 | The page of one node: its map view at detail "full" (`full` and `interfaces` present), exactly as ts/views builds it. | `ts/visualize/types.ts:58` |
| [`SearchEntry`](#interface-SearchEntry) | interface | ×3 | ×5 |  | `ts/visualize/types.ts:60-67` |
| [`ViewerAssets`](#interface-ViewerAssets) | interface | ×3 | ×5 | Everything the server serves and the static copy holds, besides the document; plain text, read once. | `ts/visualize/types.ts:90-100` |
| [`MapEdge`](#interface-MapEdge) | interface | ×2 | ×5 |  | `ts/visualize/types.ts:39-44` |
| [`SearchIndex`](#interface-SearchIndex) | interface | ×2 | ×6 |  | `ts/visualize/types.ts:69-73` |
| [`StaticDocument`](#interface-StaticDocument) | interface | ×2 | ×5 | What a static copy holds in place of the server's answers. | `ts/visualize/types.ts:76-87` |

<a id="interface-MapGraph"></a>

**`MapGraph`** · `ts/visualize/types.ts:46-55` · interface · ×9 files · ×20 uses

```ts
export interface MapGraph
```

<a id="interface-MapNode"></a>

**`MapNode`** · `ts/visualize/types.ts:37` · type · ×6 files · ×16 uses

```ts
export type MapNode
```

<a id="interface-DirectoryNode"></a>

**`DirectoryNode`** · `ts/visualize/types.ts:31-35` · interface · ×3 files · ×3 uses

```ts
export interface DirectoryNode extends NodeBase
```

<a id="interface-FileNode"></a>

**`FileNode`** · `ts/visualize/types.ts:23-29` · interface · ×3 files · ×5 uses

```ts
export interface FileNode extends NodeBase
```

<a id="interface-NodePage"></a>

**`NodePage`** · `ts/visualize/types.ts:58` · type · ×3 files · ×11 uses

```ts
export type NodePage
```

The page of one node: its map view at detail "full" (`full` and `interfaces` present), exactly as ts/views builds it.

<a id="interface-SearchEntry"></a>

**`SearchEntry`** · `ts/visualize/types.ts:60-67` · interface · ×3 files · ×5 uses

```ts
export interface SearchEntry
```

<a id="interface-ViewerAssets"></a>

**`ViewerAssets`** · `ts/visualize/types.ts:90-100` · interface · ×3 files · ×5 uses

```ts
export interface ViewerAssets
```

Everything the server serves and the static copy holds, besides the document; plain text, read once.

<a id="interface-MapEdge"></a>

**`MapEdge`** · `ts/visualize/types.ts:39-44` · interface · ×2 files · ×5 uses

```ts
export interface MapEdge
```

<a id="interface-SearchIndex"></a>

**`SearchIndex`** · `ts/visualize/types.ts:69-73` · interface · ×2 files · ×6 uses

```ts
export interface SearchIndex
```

<a id="interface-StaticDocument"></a>

**`StaticDocument`** · `ts/visualize/types.ts:76-87` · interface · ×2 files · ×5 uses

```ts
export interface StaticDocument
```

What a static copy holds in place of the server's answers.
