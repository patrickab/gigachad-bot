# `packages/memory-store/ts/repo_map/visualize/types.ts`

Defines the data shapes the map viewer's server, static copy and browser code exchange.

Consumes:
- The map's page views and repository shapes, embedded unchanged in node pages and the static document

Provides:
- The contract for the graph, node pages, search index, embedded static document and loaded assets

Invariants:
- Types only, and only type imports: the browser bundle imports this file
- Node ids are unique: a file is its path, a directory its path plus `/`, the root `/`
- Nodes are sorted by id, and edges by kind, source and target
- Graph nodes hold only what the page draws and lists; note and overview texts come with a node's page

Facts:
- A `contains` edge goes from directory to direct child, an `imports` edge from importing to imported file
- A directory node never has the state `check`
- A file's size is absent when it was unknown at the read
- In a static copy, an unavailable repository is listed but has no graph, pages or search index

## Directory

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/assets.ts`](assets.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](client/app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts`](client/canvas-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas.ts`](client/canvas.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/data.ts`](client/data.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts`](client/palette-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette.ts`](client/palette.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/sidebar-lib.ts`](client/sidebar-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts`](client/test-fixtures.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts`](client/wiki-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki.ts`](client/wiki.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/export.ts`](export.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](graph.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MapGraph`](#interface-MapGraph) | interface | ×9 | ×22 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:43-54` |
| [`MapNode`](#interface-MapNode) | type | ×6 | ×15 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:34` |
| [`NodePage`](#interface-NodePage) | type | ×3 | ×11 | The page of one node: its map view at detail "full" (`full` and `interfaces` present), exactly as ts/views builds it. | `packages/memory-store/ts/repo_map/visualize/types.ts:57` |
| [`ViewerAssets`](#interface-ViewerAssets) | interface | ×3 | ×5 | Everything the server serves and the static copy holds, besides the document; plain text, read once. | `packages/memory-store/ts/repo_map/visualize/types.ts:89-99` |
| [`DirectoryNode`](#interface-DirectoryNode) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:30-32` |
| [`FileNode`](#interface-FileNode) | interface | ×2 | ×4 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:24-28` |
| [`MapEdge`](#interface-MapEdge) | interface | ×2 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:36-41` |
| [`SearchEntry`](#interface-SearchEntry) | interface | ×2 | ×4 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:59-66` |
| [`SearchIndex`](#interface-SearchIndex) | interface | ×2 | ×6 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:68-72` |
| [`StaticDocument`](#interface-StaticDocument) | interface | ×2 | ×5 | What a static copy holds in place of the server's answers. | `packages/memory-store/ts/repo_map/visualize/types.ts:75-86` |

<a id="interface-MapGraph"></a>

**`MapGraph`** · `packages/memory-store/ts/repo_map/visualize/types.ts:43-54` · interface · ×9 files · ×22 uses

```ts
export interface MapGraph
```

<a id="interface-MapNode"></a>

**`MapNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:34` · type · ×6 files · ×15 uses

```ts
export type MapNode
```

<a id="interface-NodePage"></a>

**`NodePage`** · `packages/memory-store/ts/repo_map/visualize/types.ts:57` · type · ×3 files · ×11 uses

```ts
export type NodePage
```

The page of one node: its map view at detail "full" (`full` and `interfaces` present), exactly as ts/views builds it.

<a id="interface-ViewerAssets"></a>

**`ViewerAssets`** · `packages/memory-store/ts/repo_map/visualize/types.ts:89-99` · interface · ×3 files · ×5 uses

```ts
export interface ViewerAssets
```

Everything the server serves and the static copy holds, besides the document; plain text, read once.

<a id="interface-DirectoryNode"></a>

**`DirectoryNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:30-32` · interface · ×2 files · ×2 uses

```ts
export interface DirectoryNode extends NodeBase
```

<a id="interface-FileNode"></a>

**`FileNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:24-28` · interface · ×2 files · ×4 uses

```ts
export interface FileNode extends NodeBase
```

<a id="interface-MapEdge"></a>

**`MapEdge`** · `packages/memory-store/ts/repo_map/visualize/types.ts:36-41` · interface · ×2 files · ×5 uses

```ts
export interface MapEdge
```

<a id="interface-SearchEntry"></a>

**`SearchEntry`** · `packages/memory-store/ts/repo_map/visualize/types.ts:59-66` · interface · ×2 files · ×4 uses

```ts
export interface SearchEntry
```

<a id="interface-SearchIndex"></a>

**`SearchIndex`** · `packages/memory-store/ts/repo_map/visualize/types.ts:68-72` · interface · ×2 files · ×6 uses

```ts
export interface SearchIndex
```

<a id="interface-StaticDocument"></a>

**`StaticDocument`** · `packages/memory-store/ts/repo_map/visualize/types.ts:75-86` · interface · ×2 files · ×5 uses

```ts
export interface StaticDocument
```

What a static copy holds in place of the server's answers.
