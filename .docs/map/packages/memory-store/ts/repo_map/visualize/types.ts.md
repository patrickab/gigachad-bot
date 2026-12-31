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

- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](../views/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/assets.ts`](assets.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client.ts`](client.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](client/app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/data.ts`](client/data.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette.ts`](client/palette.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/sidebar.ts`](client/sidebar.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/test-fixtures.ts`](client/test-fixtures.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts`](client/wiki-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki.ts`](client/wiki.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/export.ts`](export.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](graph.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/server.ts`](server.ts.md)
- [`src/frontend/lib/repo-map/types.ts`](../../../../../src/frontend/lib/repo-map/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MapGraph`](#interface-MapGraph) | interface | ×14 | ×25 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:35-45` |
| [`ExplorerEvent`](#interface-ExplorerEvent) | type | ×9 | ×13 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:98-108` |
| [`NodePage`](#interface-NodePage) | type | ×8 | ×15 | A node's map view at detail "full" without folder IDs: `full` and `interfaces` are present. | `packages/memory-store/ts/repo_map/visualize/types.ts:56` |
| [`MapNode`](#interface-MapNode) | type | ×7 | ×12 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:26` |
| [`DirectoryPage`](#interface-DirectoryPage) | type | ×5 | ×4 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:53` |
| [`SearchIndex`](#interface-SearchIndex) | interface | ×5 | ×7 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:66-70` |
| [`SelectionSource`](#interface-SelectionSource) | type | ×5 | ×7 | Who changed the selection; the canvas moves its camera for every source but "canvas". | `packages/memory-store/ts/repo_map/visualize/types.ts:96` |
| [`FileNode`](#interface-FileNode) | interface | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:16-20` |
| [`MapEdge`](#interface-MapEdge) | interface | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:28-33` |
| [`SearchEntry`](#interface-SearchEntry) | interface | ×3 | ×4 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:58-64` |
| [`ViewerAssets`](#interface-ViewerAssets) | interface | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:85-93` |
| [`DirectoryNode`](#interface-DirectoryNode) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:22-24` |
| [`StaticDocument`](#interface-StaticDocument) | interface | ×2 | ×5 | What a static copy holds in place of the server's answers. | `packages/memory-store/ts/repo_map/visualize/types.ts:73-83` |
| [`DirectoryPageFull`](#interface-DirectoryPageFull) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:47-51` |

<a id="interface-MapGraph"></a>

**`MapGraph`** · `packages/memory-store/ts/repo_map/visualize/types.ts:35-45` · interface · ×14 files · ×25 uses

```ts
export interface MapGraph
```

<a id="interface-ExplorerEvent"></a>

**`ExplorerEvent`** · `packages/memory-store/ts/repo_map/visualize/types.ts:98-108` · type · ×9 files · ×13 uses

```ts
export type ExplorerEvent
```

<a id="interface-NodePage"></a>

**`NodePage`** · `packages/memory-store/ts/repo_map/visualize/types.ts:56` · type · ×8 files · ×15 uses

```ts
export type NodePage
```

A node's map view at detail "full" without folder IDs: `full` and `interfaces` are present.

<a id="interface-MapNode"></a>

**`MapNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:26` · type · ×7 files · ×12 uses

```ts
export type MapNode
```

<a id="interface-DirectoryPage"></a>

**`DirectoryPage`** · `packages/memory-store/ts/repo_map/visualize/types.ts:53` · type · ×5 files · ×4 uses

```ts
export type DirectoryPage
```

<a id="interface-SearchIndex"></a>

**`SearchIndex`** · `packages/memory-store/ts/repo_map/visualize/types.ts:66-70` · interface · ×5 files · ×7 uses

```ts
export interface SearchIndex
```

<a id="interface-SelectionSource"></a>

**`SelectionSource`** · `packages/memory-store/ts/repo_map/visualize/types.ts:96` · type · ×5 files · ×7 uses

```ts
export type SelectionSource
```

Who changed the selection; the canvas moves its camera for every source but "canvas".

<a id="interface-FileNode"></a>

**`FileNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:16-20` · interface · ×4 files · ×5 uses

```ts
export interface FileNode extends NodeBase
```

<a id="interface-MapEdge"></a>

**`MapEdge`** · `packages/memory-store/ts/repo_map/visualize/types.ts:28-33` · interface · ×3 files · ×5 uses

```ts
export interface MapEdge
```

<a id="interface-SearchEntry"></a>

**`SearchEntry`** · `packages/memory-store/ts/repo_map/visualize/types.ts:58-64` · interface · ×3 files · ×4 uses

```ts
export interface SearchEntry
```

<a id="interface-ViewerAssets"></a>

**`ViewerAssets`** · `packages/memory-store/ts/repo_map/visualize/types.ts:85-93` · interface · ×3 files · ×5 uses

```ts
export interface ViewerAssets
```

<a id="interface-DirectoryNode"></a>

**`DirectoryNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:22-24` · interface · ×2 files · ×2 uses

```ts
export interface DirectoryNode extends NodeBase
```

<a id="interface-StaticDocument"></a>

**`StaticDocument`** · `packages/memory-store/ts/repo_map/visualize/types.ts:73-83` · interface · ×2 files · ×5 uses

```ts
export interface StaticDocument
```

What a static copy holds in place of the server's answers.

<a id="interface-DirectoryPageFull"></a>

**`DirectoryPageFull`** · `packages/memory-store/ts/repo_map/visualize/types.ts:47-51` · interface · ×1 files · ×2 uses

```ts
export interface DirectoryPageFull extends Omit<DirectoryFull, "subdirectories" | "importsFrom" | "importedBy">
```
