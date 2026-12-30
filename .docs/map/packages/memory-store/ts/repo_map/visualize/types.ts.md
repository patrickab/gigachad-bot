# `packages/memory-store/ts/repo_map/visualize/types.ts`

Defines the data shapes the map viewer's server, static copy and browser code exchange.

Consumes:
- The map's view, index and repository shapes, from which the node pages and the static document are built

Provides:
- The contract for the graph, node pages, search index, embedded static document and loaded assets
- A node page is a full map view without folder IDs; a directory page also has no test directories, and its imports are plain directory paths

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
- [`packages/memory-store/ts/repo_map/views/types.ts`](../views/types.ts.md)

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
| [`MapGraph`](#interface-MapGraph) | interface | ×9 | ×19 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:34-44` |
| [`MapNode`](#interface-MapNode) | type | ×6 | ×12 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:25` |
| [`FileNode`](#interface-FileNode) | interface | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:15-19` |
| [`NodePage`](#interface-NodePage) | type | ×3 | ×8 | A node's map view at detail "full" without folder IDs: `full` and `interfaces` are present. | `packages/memory-store/ts/repo_map/visualize/types.ts:55` |
| [`ViewerAssets`](#interface-ViewerAssets) | interface | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:84-92` |
| [`DirectoryNode`](#interface-DirectoryNode) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:21-23` |
| [`DirectoryPage`](#interface-DirectoryPage) | type | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:52` |
| [`MapEdge`](#interface-MapEdge) | interface | ×2 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:27-32` |
| [`SearchEntry`](#interface-SearchEntry) | interface | ×2 | ×4 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:57-63` |
| [`SearchIndex`](#interface-SearchIndex) | interface | ×2 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:65-69` |
| [`StaticDocument`](#interface-StaticDocument) | interface | ×2 | ×5 | What a static copy holds in place of the server's answers. | `packages/memory-store/ts/repo_map/visualize/types.ts:72-82` |
| [`DirectoryPageFull`](#interface-DirectoryPageFull) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:46-50` |

<a id="interface-MapGraph"></a>

**`MapGraph`** · `packages/memory-store/ts/repo_map/visualize/types.ts:34-44` · interface · ×9 files · ×19 uses

```ts
export interface MapGraph
```

<a id="interface-MapNode"></a>

**`MapNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:25` · type · ×6 files · ×12 uses

```ts
export type MapNode
```

<a id="interface-FileNode"></a>

**`FileNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:15-19` · interface · ×3 files · ×5 uses

```ts
export interface FileNode extends NodeBase
```

<a id="interface-NodePage"></a>

**`NodePage`** · `packages/memory-store/ts/repo_map/visualize/types.ts:55` · type · ×3 files · ×8 uses

```ts
export type NodePage
```

A node's map view at detail "full" without folder IDs: `full` and `interfaces` are present.

<a id="interface-ViewerAssets"></a>

**`ViewerAssets`** · `packages/memory-store/ts/repo_map/visualize/types.ts:84-92` · interface · ×3 files · ×5 uses

```ts
export interface ViewerAssets
```

<a id="interface-DirectoryNode"></a>

**`DirectoryNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:21-23` · interface · ×2 files · ×2 uses

```ts
export interface DirectoryNode extends NodeBase
```

<a id="interface-DirectoryPage"></a>

**`DirectoryPage`** · `packages/memory-store/ts/repo_map/visualize/types.ts:52` · type · ×2 files · ×2 uses

```ts
export type DirectoryPage
```

<a id="interface-MapEdge"></a>

**`MapEdge`** · `packages/memory-store/ts/repo_map/visualize/types.ts:27-32` · interface · ×2 files · ×5 uses

```ts
export interface MapEdge
```

<a id="interface-SearchEntry"></a>

**`SearchEntry`** · `packages/memory-store/ts/repo_map/visualize/types.ts:57-63` · interface · ×2 files · ×4 uses

```ts
export interface SearchEntry
```

<a id="interface-SearchIndex"></a>

**`SearchIndex`** · `packages/memory-store/ts/repo_map/visualize/types.ts:65-69` · interface · ×2 files · ×5 uses

```ts
export interface SearchIndex
```

<a id="interface-StaticDocument"></a>

**`StaticDocument`** · `packages/memory-store/ts/repo_map/visualize/types.ts:72-82` · interface · ×2 files · ×5 uses

```ts
export interface StaticDocument
```

What a static copy holds in place of the server's answers.

<a id="interface-DirectoryPageFull"></a>

**`DirectoryPageFull`** · `packages/memory-store/ts/repo_map/visualize/types.ts:46-50` · interface · ×1 files · ×2 uses

```ts
export interface DirectoryPageFull extends Omit<DirectoryFull, "subdirectories" | "importsFrom" | "importedBy">
```
