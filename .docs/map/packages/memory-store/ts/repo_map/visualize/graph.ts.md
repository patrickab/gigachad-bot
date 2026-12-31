# `packages/memory-store/ts/repo_map/visualize/graph.ts`

Builds the map viewer's data: a repository's graph and summary, each file's or directory's page, and the search index.

Sits between the stored map and the viewer's server and static export. For the server it answers from a kept snapshot of each repository and names it by a revision, so polls and page requests do not read or send the whole map again while nothing changed.

Consumes:
- Repository snapshots, map views and the listing of known repositories
- The snapshot keeper of `notes/`, which decides when a repository is read again and gives the fingerprint a revision is made of
- The summary derivation of the viewer's browser helpers

Provides:
- A graph whose JSON is identical for an identical map and identical file sizes; the page detects changes by comparing it
- Graph nodes carry of a note or overview only its summary; `viewsHash` changes the JSON when only other text changes
- From the server's reader, a graph or summary under one shared revision, and neither when the asker already holds it
- A node's page as its full map view without folder IDs, since those are never stored and a static copy would keep them
- Separate errors for an unknown or unavailable repository and an unknown node, which the server answers as not found

Invariants:
- A repository is chosen by equality with a listed name; neither a name nor a node id is joined into a path before it matched
- Sorting is by code unit, never by locale
- The snapshot holds every ancestor directory of a file, so each node's parent is a node

State:
- The server's reader holds one snapshot keeper and a random id that is part of every revision

Facts:
- The revision only decides whether a document is sent: it moves with the fingerprint (also after `git add` or a touched file) and with a new reader, though the map may be the same
- A kept snapshot is dropped when reading it fails, or when a request finds its repository unknown or unavailable or the listing fails; otherwise every repository viewed or summarized stays in memory
- A directory's summary is the one of its overview's parts, as in the map views and pages
- File sizes are read from the working tree beside the snapshot when a graph is built, not for a summary; a file that cannot be read has none
- A directory's search text is its overview text with the leading summary cut off by its length, since the text's first line is the summary
- A file page's content hash is read from disk when the page is requested, not taken from the kept snapshot

## Directory

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`](../notes/kept-snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](types.ts.md)
- [`src/frontend/lib/repo-map/nodes.ts`](../../../../../src/frontend/lib/repo-map/nodes.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/repository.ts`](../cli/repository.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/export.ts`](export.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findAvailableRepository`](#interface-findAvailableRepository) | function | ×2 | ×2 | Throws RepositoryNotFoundError when no repository has the name or it is not available. | `packages/memory-store/ts/repo_map/visualize/graph.ts:138-146` |
| [`NodeNotFoundError`](#interface-NodeNotFoundError) | class | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/graph.ts:93-98` |
| [`RepositoryDocuments`](#interface-RepositoryDocuments) | interface | ×1 | ×1 | Everything a static copy holds of one repository, from one read of its map. | `packages/memory-store/ts/repo_map/visualize/graph.ts:105-110` |
| [`RepositoryNotFoundError`](#interface-RepositoryNotFoundError) | class | ×1 | ×1 | No known repository has the name, or its checkout is not available. | `packages/memory-store/ts/repo_map/visualize/graph.ts:86-91` |
| [`RepositoryReader`](#interface-RepositoryReader) | interface | ×1 | ×4 | Answers what a fresh read at the moment of the request would. | `packages/memory-store/ts/repo_map/visualize/graph.ts:165-170` |
| [`createRepositoryReader`](#interface-createRepositoryReader) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/graph.ts:172-214` |
| [`readKnownRepositoryDocuments`](#interface-readKnownRepositoryDocuments) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/graph.ts:112-121` |
| [`RevisionedGraph`](#interface-RevisionedGraph) | interface | ×0 | ×0 | `graph` is null when the asker already holds `revision`. An unchanged map may still get a new revision. | `packages/memory-store/ts/repo_map/visualize/graph.ts:153-156` |
| [`RevisionedSummary`](#interface-RevisionedSummary) | interface | ×0 | ×0 | `summary` is null when the asker already holds `revision`. | `packages/memory-store/ts/repo_map/visualize/graph.ts:159-162` |
| [`graphOf`](#interface-graphOf) | function | ×0 | ×0 | Equal snapshots and sizes give equal JSON text, which the page compares to notice a change. | `packages/memory-store/ts/repo_map/visualize/graph.ts:41-59` |
| [`searchIndexOf`](#interface-searchIndexOf) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/graph.ts:76-83` |
| [`viewRequestOf`](#interface-viewRequestOf) | function | ×0 | ×0 | The full view of what a node id names: an id ending with "/" is a directory, any other a file. | `packages/memory-store/ts/repo_map/visualize/graph.ts:19-23` |

<a id="interface-findAvailableRepository"></a>

**`findAvailableRepository`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:138-146` · function · ×2 files · ×2 uses

```ts
export function findAvailableRepository(repositories: readonly KnownRepository[], name: string): KnownRepository
```

Throws RepositoryNotFoundError when no repository has the name or it is not available.

<a id="interface-NodeNotFoundError"></a>

**`NodeNotFoundError`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:93-98` · class · ×1 files · ×1 uses

```ts
export class NodeNotFoundError extends Error
```

<a id="interface-RepositoryDocuments"></a>

**`RepositoryDocuments`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:105-110` · interface · ×1 files · ×1 uses

```ts
export interface RepositoryDocuments
```

Everything a static copy holds of one repository, from one read of its map.

<a id="interface-RepositoryNotFoundError"></a>

**`RepositoryNotFoundError`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:86-91` · class · ×1 files · ×1 uses

```ts
export class RepositoryNotFoundError extends Error
```

No known repository has the name, or its checkout is not available.

<a id="interface-RepositoryReader"></a>

**`RepositoryReader`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:165-170` · interface · ×1 files · ×4 uses

```ts
export interface RepositoryReader
```

Answers what a fresh read at the moment of the request would.

<a id="interface-createRepositoryReader"></a>

**`createRepositoryReader`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:172-214` · function · ×1 files · ×1 uses

```ts
export function createRepositoryReader(root?: string): RepositoryReader
```

<a id="interface-readKnownRepositoryDocuments"></a>

**`readKnownRepositoryDocuments`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:112-121` · function · ×1 files · ×1 uses

```ts
export async function readKnownRepositoryDocuments(repository: KnownRepository, root?: string): Promise<RepositoryDocuments>
```

<a id="interface-RevisionedGraph"></a>

**`RevisionedGraph`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:153-156` · interface · ×0 files · ×0 uses

```ts
export interface RevisionedGraph
```

`graph` is null when the asker already holds `revision`. An unchanged map may still get a new revision.

<a id="interface-RevisionedSummary"></a>

**`RevisionedSummary`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:159-162` · interface · ×0 files · ×0 uses

```ts
export interface RevisionedSummary
```

`summary` is null when the asker already holds `revision`.

<a id="interface-graphOf"></a>

**`graphOf`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:41-59` · function · ×0 files · ×0 uses

```ts
export function graphOf(snapshot: RepositorySnapshot, repository: string, bytesByPath: ReadonlyMap<string, number> = new Map()): MapGraph
```

Equal snapshots and sizes give equal JSON text, which the page compares to notice a change.

<a id="interface-searchIndexOf"></a>

**`searchIndexOf`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:76-83` · function · ×0 files · ×0 uses

```ts
export function searchIndexOf(snapshot: RepositorySnapshot, repository: string): SearchIndex
```

<a id="interface-viewRequestOf"></a>

**`viewRequestOf`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:19-23` · function · ×0 files · ×0 uses

```ts
export function viewRequestOf(nodeId: string): MapViewRequest
```

The full view of what a node id names: an id ending with "/" is a directory, any other a file.
