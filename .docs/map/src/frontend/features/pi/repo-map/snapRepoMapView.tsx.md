# `src/frontend/features/pi/repo-map/snapRepoMapView.tsx`

The repo map as a mode of the left sidebar: its lists there, the graph or a text in the middle, what the map tells of a…

## Directory

- [`src/frontend/features/pi/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../../factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](RepoDocs.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoGraph.tsx`](RepoGraph.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoNodePage.tsx`](RepoNodePage.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../PiTopBar.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](RepoMapSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`repoViews`](#interface-repoViews) | function | ×2 | ×2 | The map and what agents read of it need host access, the docs a `.docs` folder. | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:29-31` |
| [`RepoView`](#interface-RepoView) | type | ×1 | ×3 |  | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:22` |
| [`openAgentPart`](#interface-openAgentPart) | constant | ×1 | ×1 |  | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:87` |
| [`openDoc`](#interface-openDoc) | constant | ×1 | ×1 |  | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:86` |
| [`openGraph`](#interface-openGraph) | constant | ×1 | ×1 |  | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:84` |
| [`openNode`](#interface-openNode) | constant | ×1 | ×1 |  | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:85` |
| [`showRepoView`](#interface-showRepoView) | function | ×1 | ×1 | Shows another list in the sidebar, whose view is `id`, and its start in the middle. | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:131-135` |
| [`toggleRepoMap`](#interface-toggleRepoMap) | function | ×1 | ×1 | Opens the checkout `repo` at `firstView`, or closes it when it is open. | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:138-142` |
| [`useShownNode`](#interface-useShownNode) | function | ×1 | ×1 | The node of `repo`'s map shown beside the tab in front. | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:106-111` |
| [`useStagedEntry`](#interface-useStagedEntry) | function | ×1 | ×3 | What of the docs or the agents' parts fills the middle: `[folder, page]` or `[repo, role, name]`. | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:98-103` |
| [`repoMapView`](#interface-repoMapView) | constant | ×0 | ×0 |  | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:113-121` |

<a id="interface-repoViews"></a>

**`repoViews`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:29-31` · function · ×2 files · ×2 uses

```tsx
export function repoViews(hasHostAccess: boolean, hasDocs: boolean): readonly (readonly [RepoView, string])[]
```

The map and what agents read of it need host access, the docs a `.docs` folder.

<a id="interface-RepoView"></a>

**`RepoView`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:22` · type · ×1 files · ×3 uses

```tsx
export type RepoView
```

<a id="interface-openAgentPart"></a>

**`openAgentPart`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:87` · constant · ×1 files · ×1 uses

```tsx
export const openAgentPart
```

<a id="interface-openDoc"></a>

**`openDoc`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:86` · constant · ×1 files · ×1 uses

```tsx
export const openDoc
```

<a id="interface-openGraph"></a>

**`openGraph`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:84` · constant · ×1 files · ×1 uses

```tsx
export const openGraph
```

<a id="interface-openNode"></a>

**`openNode`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:85` · constant · ×1 files · ×1 uses

```tsx
export const openNode
```

<a id="interface-showRepoView"></a>

**`showRepoView`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:131-135` · function · ×1 files · ×1 uses

```tsx
export function showRepoView(id: string, repo: string, view: RepoView, docsFolder: string | null)
```

Shows another list in the sidebar, whose view is `id`, and its start in the middle.

<a id="interface-toggleRepoMap"></a>

**`toggleRepoMap`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:138-142` · function · ×1 files · ×1 uses

```tsx
export function toggleRepoMap(repo: string, firstView: RepoView, docsFolder: string | null)
```

Opens the checkout `repo` at `firstView`, or closes it when it is open.

<a id="interface-useShownNode"></a>

**`useShownNode`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:106-111` · function · ×1 files · ×1 uses

```tsx
export function useShownNode(repo: string): string | null
```

The node of `repo`'s map shown beside the tab in front.

<a id="interface-useStagedEntry"></a>

**`useStagedEntry`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:98-103` · function · ×1 files · ×3 uses

```tsx
export function useStagedEntry(view: "docs" | "agents"): string[] | null
```

What of the docs or the agents' parts fills the middle: `[folder, page]` or `[repo, role, name]`.

<a id="interface-repoMapView"></a>

**`repoMapView`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:113-121` · constant · ×0 files · ×0 uses

```tsx
export const repoMapView
```
