# `packages/memory-store/ts/repo_map/visualize/client/data.ts`

The one home of "static copy or served": the static copy's document, or GET requests to the server's API.

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](../client.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette.ts`](palette.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki.ts`](wiki.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`staticDocument`](#interface-staticDocument) | constant | ×4 | ×11 | The static copy's document; undefined on the served page. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:13` |
| [`fetchDocument`](#interface-fetchDocument) | function | ×2 | ×2 | GET `./api/&lt;route>?&lt;parameters>` as JSON; rejects with the response's text (or its status line) for a non-2xx answer.… | `packages/memory-store/ts/repo_map/visualize/client/data.ts:16-25` |
| [`loadGraph`](#interface-loadGraph) | function | ×2 | ×2 | A repository's graph document; rejects for a repository the source holds no graph of. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:34-39` |
| [`loadRepositories`](#interface-loadRepositories) | function | ×1 | ×1 | Every known repository as the data source lists it. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:28-31` |

<a id="interface-staticDocument"></a>

**`staticDocument`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:13` · constant · ×4 files · ×11 uses

```ts
export const staticDocument: StaticDocument | undefined
```

The static copy's document; undefined on the served page.

<a id="interface-fetchDocument"></a>

**`fetchDocument`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:16-25` · function · ×2 files · ×2 uses

```ts
export async function fetchDocument<T>(route: string, parameters: Record<string, string>): Promise<T>
```

GET `./api/<route>?<parameters>` as JSON; rejects with the response's text (or its status line) for a non-2xx answer. Served page only.

<a id="interface-loadGraph"></a>

**`loadGraph`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:34-39` · function · ×2 files · ×2 uses

```ts
export async function loadGraph(repository: string): Promise<MapGraph>
```

A repository's graph document; rejects for a repository the source holds no graph of.

<a id="interface-loadRepositories"></a>

**`loadRepositories`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:28-31` · function · ×1 files · ×1 uses

```ts
export async function loadRepositories(): Promise<KnownRepository[]>
```

Every known repository as the data source lists it.
