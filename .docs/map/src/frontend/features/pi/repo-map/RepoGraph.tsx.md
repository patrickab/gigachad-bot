# `src/frontend/features/pi/repo-map/RepoGraph.tsx`

The graph of a repository's map with its loading and failure states.

## Directory

- [`src/frontend/features/pi/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoCanvas.tsx`](RepoCanvas.tsx.md)
- [`src/frontend/features/pi/repo-map/repoGraphs.ts`](repoGraphs.ts.md)

## Imported by

- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](snapRepoMapView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RepoGraph`](#interface-RepoGraph) | function | ×0 | ×0 |  | `src/frontend/features/pi/repo-map/RepoGraph.tsx:9-14` |

<a id="interface-RepoGraph"></a>

**`RepoGraph`** · `src/frontend/features/pi/repo-map/RepoGraph.tsx:9-14` · function · ×0 files · ×0 uses

```tsx
export function RepoGraph({ repository, selectedId, isShown, onSelect }: { repository: string; selectedId: string | null; isShown: boolean; onSelect: (id: string | null) => void })
```
