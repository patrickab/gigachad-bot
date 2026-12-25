# `packages/memory-store/ts/repo_map/visualize/client/data.ts`

Loads the explorer's data, from the document embedded in a static copy or from the server's API.

The explorer runs in two forms: served live, or exported as a static copy that carries its data with it. This file is where the page tells the two apart, so that a static copy never sends a request.

Consumes:
- `REPO_MAP_STATIC` on the global object, which a static copy's graph.js sets before the client runs
- The server's JSON routes under `./api/`, relative to the page
- The `ETag` of the graph and summary routes and their 304 answer to a matching `If-None-Match`

Provides:
- Repository list, repository summary and graph document in either form
- A graph poll that answers null while the server's graph has the held revision
- A summary that, served, is the held one when the server answers 304
- The static document itself, whose absence tells other modules that the page is served
- A generic GET for the served page that, on an error status, rejects with the response's text, or with the status line when that is empty

Invariants:
- Request URLs stay relative, so the page works behind a proxy that mounts it under a path prefix
- The generic GET is for the served page only: callers check for a static copy first

State:
- The last summary and its revision per repository name, in memory for the page's lifetime

Facts:
- The static document is read once when the module loads, so it must be set before
- It is read through `globalThis` so that tests can load the module outside a browser
- The revision is the `ETag` header as received, sent back unchanged

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](../client.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette.ts`](palette.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki.ts`](wiki.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`staticDocument`](#interface-staticDocument) | constant | ×4 | ×11 | The static copy's document; undefined on the served page. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:14` |
| [`fetchDocument`](#interface-fetchDocument) | function | ×2 | ×2 | GET `./api/&lt;route>?&lt;parameters>` as JSON; rejects for a non-2xx answer. Served page only. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:33-35` |
| [`loadRepositories`](#interface-loadRepositories) | function | ×1 | ×1 | Every known repository as the data source lists it. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:38-41` |
| [`loadSummary`](#interface-loadSummary) | function | ×1 | ×1 | What the start page shows of a repository: the server's summary, in a static copy that of the embedded graph. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:61-70` |
| [`pollGraph`](#interface-pollGraph) | function | ×1 | ×1 | loadGraph for the reload loop: null when the server's graph still has `heldRevision`. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:79-85` |
| [`PolledGraph`](#interface-PolledGraph) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/data.ts:72-76` |
| [`loadGraph`](#interface-loadGraph) | function | ×0 | ×0 | A repository's graph document; rejects for a repository the source holds no graph of. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:44-49` |

<a id="interface-staticDocument"></a>

**`staticDocument`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:14` · constant · ×4 files · ×11 uses

```ts
export const staticDocument: StaticDocument | undefined
```

The static copy's document; undefined on the served page.

<a id="interface-fetchDocument"></a>

**`fetchDocument`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:33-35` · function · ×2 files · ×2 uses

```ts
export async function fetchDocument<T>(route: string, parameters: Record<string, string>): Promise<T>
```

GET `./api/<route>?<parameters>` as JSON; rejects for a non-2xx answer. Served page only.

<a id="interface-loadRepositories"></a>

**`loadRepositories`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:38-41` · function · ×1 files · ×1 uses

```ts
export async function loadRepositories(): Promise<KnownRepository[]>
```

Every known repository as the data source lists it.

<a id="interface-loadSummary"></a>

**`loadSummary`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:61-70` · function · ×1 files · ×1 uses

```ts
export async function loadSummary(repository: string): Promise<RepositorySummary>
```

What the start page shows of a repository: the server's summary, in a static copy that of the embedded graph.

<a id="interface-pollGraph"></a>

**`pollGraph`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:79-85` · function · ×1 files · ×1 uses

```ts
export async function pollGraph(repository: string, heldRevision: string | null): Promise<PolledGraph | null>
```

loadGraph for the reload loop: null when the server's graph still has `heldRevision`.

<a id="interface-PolledGraph"></a>

**`PolledGraph`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:72-76` · interface · ×0 files · ×0 uses

```ts
export interface PolledGraph
```

<a id="interface-loadGraph"></a>

**`loadGraph`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:44-49` · function · ×0 files · ×0 uses

```ts
export async function loadGraph(repository: string): Promise<MapGraph>
```

A repository's graph document; rejects for a repository the source holds no graph of.
