# `ts/visualize/graph.ts`

Builds the viewer's documents of a repository: the file and directory graph, each node's page, the search index.

Also holds the server's repository reader, which keeps the last snapshot of each viewed repository so node pages and the search index are answered without a whole-repository read while nothing changed.

Consumes:
- listRepositories, readMapViews, readRepository, repoStoreName, resolveStore (ts/index.ts)
- directoryMapViewOf, directoryStateOf, fullFileMapViewOf, interfacesOfFile (ts/views/views.ts)
- readTree (ts/module-map/tree.ts), isMissingFileError (ts/module-map/module-lines.ts), CACHE_DIRECTORY (ts/analysis/cache.ts)

Provides:
- graphOf(snapshot, repository, bytesByPath?)
- readMapGraph, readKnownRepositoryGraph, readRepositoryGraph
- viewRequestOf(nodeId): the full view request a node id names
- readNodePage: a node's page by a fresh read (contract explorer-api)
- searchIndexOf, readRepositorySearchIndex: the search index (contract explorer-api)
- createRepositoryReader(root?): graph (always fresh, kept), page and searchIndex (from the kept snapshot while unchanged)
- readKnownRepositoryDocuments: graph, every node's page and search index of one repository from one read, for the static copy
- findAvailableRepository, RepositoryNotFoundError, NodeNotFoundError

Invariants:
- Deterministic: the same snapshot gives the same JSON text; sorting is by code unit, never locale (the page's change detection depends on it)
- Edges: `contains` from a directory to what is directly inside it, `imports` from a file to each file it imports
- A repository is selected from the listing by equality, never joined into a path; a node id only selects a view, never a path
- An unknown or unavailable name throws RepositoryNotFoundError, a node id naming no directory (resp. file) NodeNotFoundError; other failures are failed reads
- A node's page is the ts/views view at detail full unchanged; the export builds every page (directory and file) from the same snapshot as the graph, one read
- Search entries come from the graph's nodes, so ids and summaries match the graph; their text holds neither path nor summary (a directory's text is its overview text after the first line)
- Relies on the snapshot holding every ancestor directory of a shown file
- A kept snapshot is reused only while its stat fingerprint matches: the git index (in `.git/`, or the git directory a linked worktree's `.git` file names), .repomapignore, every tree file (lstat) and every store file but the parse cache; it is taken before the read so a change during the read forces the next reread
- Anything new a snapshot depends on must join the fingerprint, or pages go stale
- A kept file page's contentHash is the sha256 of the file read at the request

State:
- Per reader: one pending or finished read per repository name in memory; replaced on reread, dropped when the name is unknown or unavailable or the read failed

Facts:
- On gigachad-t3code (5,700 files): cold page about 1.5 s, kept page 16-41 ms, fingerprint check about 10 ms
- A write during a read that keeps size and falls in the file system's timestamp granularity goes unseen
- The search index costs about 770 ms on gigachad-t3code even from a kept snapshot (not measured why)

## Directory

- [`ts/visualize/`](../visualize.md)

## Imports

- [`ts/analysis/cache.ts`](../analysis/cache.ts.md)
- [`ts/index.ts`](../index.ts.md)
- [`ts/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`ts/module-map/tree.ts`](../module-map/tree.ts.md)
- [`ts/views/views.ts`](../views/views.ts.md)
- [`ts/visualize/types.ts`](types.ts.md)

## Imported by

- [`ts/cli/repository.ts`](../cli/repository.ts.md)
- [`ts/visualize/export.ts`](export.ts.md)
- [`ts/visualize/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findAvailableRepository`](#interface-findAvailableRepository) | function | ×2 | ×2 | The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available. | `ts/visualize/graph.ts:197-204` |
| [`NodeNotFoundError`](#interface-NodeNotFoundError) | class | ×1 | ×1 | The node id names no directory (resp. file) of the map at the read. | `ts/visualize/graph.ts:133-138` |
| [`RepositoryDocuments`](#interface-RepositoryDocuments) | interface | ×1 | ×1 | Everything a static copy holds of one repository, read together. | `ts/visualize/graph.ts:163-168` |
| [`RepositoryNotFoundError`](#interface-RepositoryNotFoundError) | class | ×1 | ×1 | The name is no known repository, or the repository is not available: nothing to read, unlike a failed read. | `ts/visualize/graph.ts:125-130` |
| [`RepositoryReader`](#interface-RepositoryReader) | interface | ×1 | ×3 | The documents of the repositories listed under one root, each answer equal to a fresh read at its request. | `ts/visualize/graph.ts:229-234` |
| [`createRepositoryReader`](#interface-createRepositoryReader) | function | ×1 | ×1 | A reader keeping the last snapshot of each repository it read, reused while the repository is unchanged. | `ts/visualize/graph.ts:253-302` |
| [`readKnownRepositoryDocuments`](#interface-readKnownRepositoryDocuments) | function | ×1 | ×1 | The graph, every node's page and the search index of a listed repository, read from its recorded checkout. | `ts/visualize/graph.ts:171-180` |
| [`graphOf`](#interface-graphOf) | function | ×0 | ×0 | The snapshot as the viewer's document of the repository named `repository`; `bytesByPath` sizes the files it holds. | `ts/visualize/graph.ts:82-100` |
| [`readKnownRepositoryGraph`](#interface-readKnownRepositoryGraph) | function | ×0 | ×0 | The document of a listed repository, read from its recorded checkout into its own store. | `ts/visualize/graph.ts:207-209` |
| [`readMapGraph`](#interface-readMapGraph) | function | ×0 | ×0 | The document of the working tree of the repository holding `repositoryDir`, named by its store. | `ts/visualize/graph.ts:151-154` |
| [`readNodePage`](#interface-readNodePage) | function | ×0 | ×0 | The page of the node `nodeId` of the working tree of the repository holding `repositoryDir`. | `ts/visualize/graph.ts:157-160` |
| [`readRepositoryGraph`](#interface-readRepositoryGraph) | function | ×0 | ×0 | The document of the repository listed as `name` under `root` (default memory-store's). | `ts/visualize/graph.ts:217-219` |
| [`readRepositorySearchIndex`](#interface-readRepositorySearchIndex) | function | ×0 | ×0 | The search index of the repository listed as `name` under `root`. | `ts/visualize/graph.ts:222-226` |
| [`searchIndexOf`](#interface-searchIndexOf) | function | ×0 | ×0 | The search index of the snapshot: one entry per node of its graph, in the graph's order. | `ts/visualize/graph.ts:119-122` |
| [`viewRequestOf`](#interface-viewRequestOf) | function | ×0 | ×0 | The full view a node id asks for: an id ending with "/" is the directory without that slash ("/" the root ""), any… | `ts/visualize/graph.ts:49-53` |

<a id="interface-findAvailableRepository"></a>

**`findAvailableRepository`** · `ts/visualize/graph.ts:197-204` · function · ×2 files · ×2 uses

```ts
export function findAvailableRepository(repositories: readonly KnownRepository[], name: string): KnownRepository
```

The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available.

<a id="interface-NodeNotFoundError"></a>

**`NodeNotFoundError`** · `ts/visualize/graph.ts:133-138` · class · ×1 files · ×1 uses

```ts
export class NodeNotFoundError extends Error
```

The node id names no directory (resp. file) of the map at the read.

<a id="interface-RepositoryDocuments"></a>

**`RepositoryDocuments`** · `ts/visualize/graph.ts:163-168` · interface · ×1 files · ×1 uses

```ts
export interface RepositoryDocuments
```

Everything a static copy holds of one repository, read together.

<a id="interface-RepositoryNotFoundError"></a>

**`RepositoryNotFoundError`** · `ts/visualize/graph.ts:125-130` · class · ×1 files · ×1 uses

```ts
export class RepositoryNotFoundError extends Error
```

The name is no known repository, or the repository is not available: nothing to read, unlike a failed read.

<a id="interface-RepositoryReader"></a>

**`RepositoryReader`** · `ts/visualize/graph.ts:229-234` · interface · ×1 files · ×3 uses

```ts
export interface RepositoryReader
```

The documents of the repositories listed under one root, each answer equal to a fresh read at its request.

<a id="interface-createRepositoryReader"></a>

**`createRepositoryReader`** · `ts/visualize/graph.ts:253-302` · function · ×1 files · ×1 uses

```ts
export function createRepositoryReader(root?: string): RepositoryReader
```

A reader keeping the last snapshot of each repository it read, reused while the repository is unchanged.

- Unchanged: every stat the fingerprint covers is equal, checked at each request (about 10 ms at 5,700 files)
- One kept read per listed name; a name found unavailable or unknown drops its read, so memory holds only the
  repositories being viewed. Concurrent requests share one pending read

<a id="interface-readKnownRepositoryDocuments"></a>

**`readKnownRepositoryDocuments`** · `ts/visualize/graph.ts:171-180` · function · ×1 files · ×1 uses

```ts
export async function readKnownRepositoryDocuments(repository: KnownRepository, root?: string): Promise<RepositoryDocuments>
```

The graph, every node's page and the search index of a listed repository, read from its recorded checkout.

<a id="interface-graphOf"></a>

**`graphOf`** · `ts/visualize/graph.ts:82-100` · function · ×0 files · ×0 uses

```ts
export function graphOf(snapshot: RepositorySnapshot, repository: string, bytesByPath: ReadonlyMap<string, number> = new Map()): MapGraph
```

The snapshot as the viewer's document of the repository named `repository`; `bytesByPath` sizes the files it holds.

<a id="interface-readKnownRepositoryGraph"></a>

**`readKnownRepositoryGraph`** · `ts/visualize/graph.ts:207-209` · function · ×0 files · ×0 uses

```ts
export function readKnownRepositoryGraph(repository: KnownRepository, root?: string): Promise<MapGraph>
```

The document of a listed repository, read from its recorded checkout into its own store.

<a id="interface-readMapGraph"></a>

**`readMapGraph`** · `ts/visualize/graph.ts:151-154` · function · ×0 files · ×0 uses

```ts
export async function readMapGraph(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<MapGraph>
```

The document of the working tree of the repository holding `repositoryDir`, named by its store.

<a id="interface-readNodePage"></a>

**`readNodePage`** · `ts/visualize/graph.ts:157-160` · function · ×0 files · ×0 uses

```ts
export async function readNodePage(repositoryDir: string, nodeId: string, options: Partial<StoreOptions> = {}): Promise<NodePage>
```

The page of the node `nodeId` of the working tree of the repository holding `repositoryDir`.

<a id="interface-readRepositoryGraph"></a>

**`readRepositoryGraph`** · `ts/visualize/graph.ts:217-219` · function · ×0 files · ×0 uses

```ts
export async function readRepositoryGraph(name: string, root?: string): Promise<MapGraph>
```

The document of the repository listed as `name` under `root` (default memory-store's).

<a id="interface-readRepositorySearchIndex"></a>

**`readRepositorySearchIndex`** · `ts/visualize/graph.ts:222-226` · function · ×0 files · ×0 uses

```ts
export async function readRepositorySearchIndex(name: string, root?: string): Promise<SearchIndex>
```

The search index of the repository listed as `name` under `root`.

<a id="interface-searchIndexOf"></a>

**`searchIndexOf`** · `ts/visualize/graph.ts:119-122` · function · ×0 files · ×0 uses

```ts
export function searchIndexOf(snapshot: RepositorySnapshot, repository: string): SearchIndex
```

The search index of the snapshot: one entry per node of its graph, in the graph's order.

<a id="interface-viewRequestOf"></a>

**`viewRequestOf`** · `ts/visualize/graph.ts:49-53` · function · ×0 files · ×0 uses

```ts
export function viewRequestOf(nodeId: string): MapViewRequest
```

The full view a node id asks for: an id ending with "/" is the directory without that slash ("/" the root ""), any other the file.
