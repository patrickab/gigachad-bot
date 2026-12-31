# `src/frontend/features/pi/repo-map/repoGraphs.ts`

The graphs of the repositories' maps, shared by the tree, the drawing and the pages, and read again while one of them…

## Directory

- [`src/frontend/features/pi/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/repoMap.ts`](../../../lib/domain/repoMap.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/repo-map/RepoGraph.tsx`](RepoGraph.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoNodePage.tsx`](RepoNodePage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useRepoGraph`](#interface-useRepoGraph) | function | ×3 | ×3 | The graph of `repository`, kept while mounted and kept current while `isShown`. | `src/frontend/features/pi/repo-map/repoGraphs.ts:90-95` |
| [`RepoGraph`](#interface-RepoGraph) | interface | ×0 | ×0 |  | `src/frontend/features/pi/repo-map/repoGraphs.ts:15-19` |

<a id="interface-useRepoGraph"></a>

**`useRepoGraph`** · `src/frontend/features/pi/repo-map/repoGraphs.ts:90-95` · function · ×3 files · ×3 uses

```ts
export function useRepoGraph(repository: string, isShown: boolean): RepoGraph
```

The graph of `repository`, kept while mounted and kept current while `isShown`.

<a id="interface-RepoGraph"></a>

**`RepoGraph`** · `src/frontend/features/pi/repo-map/repoGraphs.ts:15-19` · interface · ×0 files · ×0 uses

```ts
export interface RepoGraph
```
