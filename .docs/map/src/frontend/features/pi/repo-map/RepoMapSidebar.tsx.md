# `src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`

The left sidebar of the repo map: a switch over the file tree with its search, the pages of the docs and what agents…

## Directory

- [`src/frontend/features/pi/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/TreeGuides.tsx`](../../../components/ui/TreeGuides.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../../factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](RepoDocs.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoNodePage.tsx`](RepoNodePage.tsx.md)
- [`src/frontend/features/pi/repo-map/repoGraphs.ts`](repoGraphs.ts.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](snapRepoMapView.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/repo-map/nodes.ts`](../../../lib/repo-map/nodes.ts.md)
- [`src/frontend/lib/repo-map/palette-lib.ts`](../../../lib/repo-map/palette-lib.ts.md)
- [`src/frontend/lib/repo-map/sidebar-lib.ts`](../../../lib/repo-map/sidebar-lib.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](snapRepoMapView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RepoMapSidebar`](#interface-RepoMapSidebar) | function | ×0 | ×0 | `projectRepo`: checkout it was opened for, null to follow the session in front. | `src/frontend/features/pi/repo-map/RepoMapSidebar.tsx:125-130` |

<a id="interface-RepoMapSidebar"></a>

**`RepoMapSidebar`** · `src/frontend/features/pi/repo-map/RepoMapSidebar.tsx:125-130` · function · ×0 files · ×0 uses

```tsx
export function RepoMapSidebar({ id, view, projectRepo }: { id: string; view: RepoView | ""; projectRepo: string | null })
```

`projectRepo`: checkout it was opened for, null to follow the session in front.
