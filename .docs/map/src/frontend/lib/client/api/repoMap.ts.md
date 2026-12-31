# `src/frontend/lib/client/api/repoMap.ts`

Reads what the repo map knows of a repository, by its name there, through the backend from the machine's explorer.…

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/repoMap.ts`](../../domain/repoMap.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readRepoMapGraph`](#interface-readRepoMapGraph) | constant | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:22-23` |
| [`readRepoMapPage`](#interface-readRepoMapPage) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:25-27` |
| [`readRepoMapSearchIndex`](#interface-readRepoMapSearchIndex) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/repoMap.ts:29-31` |

<a id="interface-readRepoMapGraph"></a>

**`readRepoMapGraph`** · `src/frontend/lib/client/api/repoMap.ts:22-23` · constant · ×1 files · ×1 uses

```ts
export const readRepoMapGraph
```

<a id="interface-readRepoMapPage"></a>

**`readRepoMapPage`** · `src/frontend/lib/client/api/repoMap.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function readRepoMapPage(repository: string, nodeId: string): Promise<NodePage>
```

<a id="interface-readRepoMapSearchIndex"></a>

**`readRepoMapSearchIndex`** · `src/frontend/lib/client/api/repoMap.ts:29-31` · function · ×1 files · ×1 uses

```ts
export async function readRepoMapSearchIndex(repository: string): Promise<SearchIndex>
```
