# `packages/memory-store/ts/repo_map/visualize/graph.ts`

Builds the map viewer's data: a repository's graph, the page of each file or directory, and the search index.

Sits between the stored map and the viewer's server and static export. For the server it also keeps the last read of each repository, so polling the graph and opening pages do not read the whole map again while nothing changed.

Consumes:
- Repository snapshots, map views and the listing of known repositories
- File system stats of the git index, `.repomapignore`, all tree files and the store's files, to detect changes

Provides:
- A graph whose JSON is identical for an identical map and identical file sizes; the page detects changes by comparing it
- Graph, page and search answers equal to a fresh read unless the fingerprint missed a change, from a kept snapshot where possible
- Separate errors for an unknown or unavailable repository and an unknown node, which the server answers as not found

Invariants:
- A repository is chosen by equality with a listed name; neither a name nor a node id is joined into a path before it matched
- The change fingerprint is taken before the read it covers and must include everything a snapshot depends on, or every answer goes stale
- Sorting is by code unit, never by locale
- The snapshot holds every ancestor directory of a file, so each node's parent is a node

State:
- The server's reader keeps one snapshot with its fingerprint per repository name, in memory

Facts:
- No request forces a fresh read: a change the fingerprint misses stays hidden until the next one it sees
- A kept snapshot is dropped only when its repository is unknown or unavailable at a request, or when the listing of repositories or its own read fails, so every repository viewed stays in memory
- A write during a read that keeps the size within the file system's timestamp granularity goes unnoticed
- A directory's summary here is the first line of its overview text, unlike the map views, which prefer the structured summary
- File sizes are read from the working tree beside the snapshot at every graph request; a file that cannot be read has none
- The parse cache is left out of the fingerprint
- A linked worktree's `.git` file is followed to find its git index

## Directory

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/cache.ts`](../analysis/cache.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/repository.ts`](../cli/repository.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/export.ts`](export.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findAvailableRepository`](#interface-findAvailableRepository) | function | ×2 | ×2 | The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available. | `packages/memory-store/ts/repo_map/visualize/graph.ts:197-204` |
| [`NodeNotFoundError`](#interface-NodeNotFoundError) | class | ×1 | ×1 | The node id names no directory (resp. file) of the map at the read. | `packages/memory-store/ts/repo_map/visualize/graph.ts:133-138` |
| [`RepositoryDocuments`](#interface-RepositoryDocuments) | interface | ×1 | ×1 | Everything a static copy holds of one repository, read together. | `packages/memory-store/ts/repo_map/visualize/graph.ts:163-168` |
| [`RepositoryNotFoundError`](#interface-RepositoryNotFoundError) | class | ×1 | ×1 | The name is no known repository, or the repository is not available: nothing to read, unlike a failed read. | `packages/memory-store/ts/repo_map/visualize/graph.ts:125-130` |
| [`RepositoryReader`](#interface-RepositoryReader) | interface | ×1 | ×3 | The documents of the repositories listed under one root, each answer equal to a fresh read at its request. | `packages/memory-store/ts/repo_map/visualize/graph.ts:229-233` |
| [`createRepositoryReader`](#interface-createRepositoryReader) | function | ×1 | ×1 | A reader keeping the last snapshot of each repository it read, reused while the repository is unchanged. | `packages/memory-store/ts/repo_map/visualize/graph.ts:252-301` |
| [`readKnownRepositoryDocuments`](#interface-readKnownRepositoryDocuments) | function | ×1 | ×1 | The graph, every node's page and the search index of a listed repository, read from its recorded checkout. | `packages/memory-store/ts/repo_map/visualize/graph.ts:171-180` |
| [`graphOf`](#interface-graphOf) | function | ×0 | ×0 | The snapshot as the viewer's document of the repository named `repository`; `bytesByPath` sizes the files it holds. | `packages/memory-store/ts/repo_map/visualize/graph.ts:82-100` |
| [`readKnownRepositoryGraph`](#interface-readKnownRepositoryGraph) | function | ×0 | ×0 | The document of a listed repository, read from its recorded checkout into its own store. | `packages/memory-store/ts/repo_map/visualize/graph.ts:207-209` |
| [`readMapGraph`](#interface-readMapGraph) | function | ×0 | ×0 | The document of the working tree of the repository holding `repositoryDir`, named by its store. | `packages/memory-store/ts/repo_map/visualize/graph.ts:151-154` |
| [`readNodePage`](#interface-readNodePage) | function | ×0 | ×0 | The page of the node `nodeId` of the working tree of the repository holding `repositoryDir`. | `packages/memory-store/ts/repo_map/visualize/graph.ts:157-160` |
| [`readRepositoryGraph`](#interface-readRepositoryGraph) | function | ×0 | ×0 | The document of the repository listed as `name` under `root` (default memory-store's). | `packages/memory-store/ts/repo_map/visualize/graph.ts:217-219` |
| [`readRepositorySearchIndex`](#interface-readRepositorySearchIndex) | function | ×0 | ×0 | The search index of the repository listed as `name` under `root`. | `packages/memory-store/ts/repo_map/visualize/graph.ts:222-226` |
| [`searchIndexOf`](#interface-searchIndexOf) | function | ×0 | ×0 | The search index of the snapshot: one entry per node of its graph, in the graph's order. | `packages/memory-store/ts/repo_map/visualize/graph.ts:119-122` |
| [`viewRequestOf`](#interface-viewRequestOf) | function | ×0 | ×0 | The full view a node id asks for: an id ending with "/" is the directory without that slash ("/" the root ""), any… | `packages/memory-store/ts/repo_map/visualize/graph.ts:49-53` |

<a id="interface-findAvailableRepository"></a>

**`findAvailableRepository`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:197-204` · function · ×2 files · ×2 uses

```ts
export function findAvailableRepository(repositories: readonly KnownRepository[], name: string): KnownRepository
```

The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available.

<a id="interface-NodeNotFoundError"></a>

**`NodeNotFoundError`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:133-138` · class · ×1 files · ×1 uses

```ts
export class NodeNotFoundError extends Error
```

The node id names no directory (resp. file) of the map at the read.

<a id="interface-RepositoryDocuments"></a>

**`RepositoryDocuments`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:163-168` · interface · ×1 files · ×1 uses

```ts
export interface RepositoryDocuments
```

Everything a static copy holds of one repository, read together.

<a id="interface-RepositoryNotFoundError"></a>

**`RepositoryNotFoundError`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:125-130` · class · ×1 files · ×1 uses

```ts
export class RepositoryNotFoundError extends Error
```

The name is no known repository, or the repository is not available: nothing to read, unlike a failed read.

<a id="interface-RepositoryReader"></a>

**`RepositoryReader`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:229-233` · interface · ×1 files · ×3 uses

```ts
export interface RepositoryReader
```

The documents of the repositories listed under one root, each answer equal to a fresh read at its request.

<a id="interface-createRepositoryReader"></a>

**`createRepositoryReader`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:252-301` · function · ×1 files · ×1 uses

```ts
export function createRepositoryReader(root?: string): RepositoryReader
```

A reader keeping the last snapshot of each repository it read, reused while the repository is unchanged.

- Unchanged: every stat the fingerprint covers is equal, checked at each request (about 10 ms at 5,700 files)
- One kept read per listed name; a name found unavailable or unknown drops its read, so memory holds only the
  repositories being viewed. Concurrent requests share one pending read

<a id="interface-readKnownRepositoryDocuments"></a>

**`readKnownRepositoryDocuments`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:171-180` · function · ×1 files · ×1 uses

```ts
export async function readKnownRepositoryDocuments(repository: KnownRepository, root?: string): Promise<RepositoryDocuments>
```

The graph, every node's page and the search index of a listed repository, read from its recorded checkout.

<a id="interface-graphOf"></a>

**`graphOf`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:82-100` · function · ×0 files · ×0 uses

```ts
export function graphOf(snapshot: RepositorySnapshot, repository: string, bytesByPath: ReadonlyMap<string, number> = new Map()): MapGraph
```

The snapshot as the viewer's document of the repository named `repository`; `bytesByPath` sizes the files it holds.

<a id="interface-readKnownRepositoryGraph"></a>

**`readKnownRepositoryGraph`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:207-209` · function · ×0 files · ×0 uses

```ts
export function readKnownRepositoryGraph(repository: KnownRepository, root?: string): Promise<MapGraph>
```

The document of a listed repository, read from its recorded checkout into its own store.

<a id="interface-readMapGraph"></a>

**`readMapGraph`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:151-154` · function · ×0 files · ×0 uses

```ts
export async function readMapGraph(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<MapGraph>
```

The document of the working tree of the repository holding `repositoryDir`, named by its store.

<a id="interface-readNodePage"></a>

**`readNodePage`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:157-160` · function · ×0 files · ×0 uses

```ts
export async function readNodePage(repositoryDir: string, nodeId: string, options: Partial<StoreOptions> = {}): Promise<NodePage>
```

The page of the node `nodeId` of the working tree of the repository holding `repositoryDir`.

<a id="interface-readRepositoryGraph"></a>

**`readRepositoryGraph`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:217-219` · function · ×0 files · ×0 uses

```ts
export async function readRepositoryGraph(name: string, root?: string): Promise<MapGraph>
```

The document of the repository listed as `name` under `root` (default memory-store's).

<a id="interface-readRepositorySearchIndex"></a>

**`readRepositorySearchIndex`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:222-226` · function · ×0 files · ×0 uses

```ts
export async function readRepositorySearchIndex(name: string, root?: string): Promise<SearchIndex>
```

The search index of the repository listed as `name` under `root`.

<a id="interface-searchIndexOf"></a>

**`searchIndexOf`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:119-122` · function · ×0 files · ×0 uses

```ts
export function searchIndexOf(snapshot: RepositorySnapshot, repository: string): SearchIndex
```

The search index of the snapshot: one entry per node of its graph, in the graph's order.

<a id="interface-viewRequestOf"></a>

**`viewRequestOf`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:49-53` · function · ×0 files · ×0 uses

```ts
export function viewRequestOf(nodeId: string): MapViewRequest
```

The full view a node id asks for: an id ending with "/" is the directory without that slash ("/" the root ""), any other the file.
