# `ts/visualize/graph.ts`

Builds the viewer's graph document of files and directories from a repository snapshot.

Consumes:
- listRepositories, readRepository, repoStoreName (ts/index.ts)
- directoryStateOf (ts/views/views.ts)

Provides:
- graphOf(snapshot, repository)
- readMapGraph, readKnownRepositoryGraph, readRepositoryGraph
- findAvailableRepository, RepositoryNotFoundError

Invariants:
- Deterministic: the same snapshot gives the same JSON text; sorting is by code unit, never locale (the page's change detection depends on it)
- Edges: `contains` from a directory to what is directly inside it, `imports` from a file to each file it imports
- A repository is selected from the listing by equality, never joined into a path
- An unknown or unavailable name throws RepositoryNotFoundError; other failures are failed reads
- Relies on the snapshot holding every ancestor directory of a shown file

## Directory

- [`ts/visualize/`](../visualize.md)

## Imports

- [`ts/index.ts`](../index.ts.md)
- [`ts/views/views.ts`](../views/views.ts.md)
- [`ts/visualize/types.ts`](types.ts.md)

## Imported by

- [`ts/cli/repository.ts`](../cli/repository.ts.md)
- [`ts/visualize/export.ts`](export.ts.md)
- [`ts/visualize/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findAvailableRepository`](#interface-findAvailableRepository) | function | ×2 | ×2 | The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available. | `ts/visualize/graph.ts:82-89` |
| [`RepositoryNotFoundError`](#interface-RepositoryNotFoundError) | class | ×1 | ×1 | The name is no known repository, or the repository is not available: nothing to read, unlike a failed read. | `ts/visualize/graph.ts:68-73` |
| [`readKnownRepositoryGraph`](#interface-readKnownRepositoryGraph) | function | ×1 | ×1 | The document of a listed repository, read from its recorded checkout into its own store. | `ts/visualize/graph.ts:92-94` |
| [`readRepositoryGraph`](#interface-readRepositoryGraph) | function | ×1 | ×1 | The document of the repository listed as `name` under `root` (default memory-store's). | `ts/visualize/graph.ts:97-100` |
| [`graphOf`](#interface-graphOf) | function | ×0 | ×0 | The snapshot as the viewer's document of the repository named `repository`. | `ts/visualize/graph.ts:50-65` |
| [`readMapGraph`](#interface-readMapGraph) | function | ×0 | ×0 | The document of the working tree of the repository holding `repositoryDir`, named by its store. | `ts/visualize/graph.ts:76-79` |

<a id="interface-findAvailableRepository"></a>

**`findAvailableRepository`** · `ts/visualize/graph.ts:82-89` · function · ×2 files · ×2 uses

```ts
export function findAvailableRepository(repositories: readonly KnownRepository[], name: string): KnownRepository
```

The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available.

<a id="interface-RepositoryNotFoundError"></a>

**`RepositoryNotFoundError`** · `ts/visualize/graph.ts:68-73` · class · ×1 files · ×1 uses

```ts
export class RepositoryNotFoundError extends Error
```

The name is no known repository, or the repository is not available: nothing to read, unlike a failed read.

<a id="interface-readKnownRepositoryGraph"></a>

**`readKnownRepositoryGraph`** · `ts/visualize/graph.ts:92-94` · function · ×1 files · ×1 uses

```ts
export function readKnownRepositoryGraph(repository: KnownRepository, root?: string): Promise<MapGraph>
```

The document of a listed repository, read from its recorded checkout into its own store.

<a id="interface-readRepositoryGraph"></a>

**`readRepositoryGraph`** · `ts/visualize/graph.ts:97-100` · function · ×1 files · ×1 uses

```ts
export async function readRepositoryGraph(name: string, root?: string): Promise<MapGraph>
```

The document of the repository listed as `name` under `root` (default memory-store's).

<a id="interface-graphOf"></a>

**`graphOf`** · `ts/visualize/graph.ts:50-65` · function · ×0 files · ×0 uses

```ts
export function graphOf(snapshot: RepositorySnapshot, repository: string): MapGraph
```

The snapshot as the viewer's document of the repository named `repository`.

<a id="interface-readMapGraph"></a>

**`readMapGraph`** · `ts/visualize/graph.ts:76-79` · function · ×0 files · ×0 uses

```ts
export async function readMapGraph(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<MapGraph>
```

The document of the working tree of the repository holding `repositoryDir`, named by its store.
