# `src/frontend/features/pi/repo-map`

?

## Parent

- [`src/frontend/features/pi/`](../pi.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`RepoCanvas.tsx`](repo-map/RepoCanvas.tsx.md)           | The drawing of a repository's map: files and directories as nested circles with their imports, to zoom into and to… |
| [`RepoDocs.tsx`](repo-map/RepoDocs.tsx.md)               | The wiki of a repository's `.docs`: the list of its pages for the sidebar, and one page for the middle. A link to… |
| [`RepoGraph.tsx`](repo-map/RepoGraph.tsx.md)             | The graph of a repository's map with its loading and failure states. |
| [`RepoMapSidebar.tsx`](repo-map/RepoMapSidebar.tsx.md)   | The left sidebar of the repo map: a switch over the file tree with its search, the pages of the docs and what agents… |
| [`RepoNodePage.tsx`](repo-map/RepoNodePage.tsx.md)       | What the repo map tells of one file or directory, as one block of Markdown whose lines open the nodes they name. |
| [`nodePageMarkdown.ts`](repo-map/nodePageMarkdown.ts.md) | The repo map's page of a file or directory as Markdown, with the node each line names. |
| [`repoCanvas.css`](repo-map/repoCanvas.css.md)           | The app's look of the explorer's canvas (lib/repo-map/canvas.ts), which brings its own elements and classes. The canvas… |
| [`repoGraphs.ts`](repo-map/repoGraphs.ts.md)             | The graphs of the repositories' maps, shared by the tree, the drawing and the pages, and read again while one of them… |
| [`repoWiki.ts`](repo-map/repoWiki.ts.md)                 | Builds the page tree of the wiki view from the Markdown files in a repository's `.docs` folder. |
| [`snapRepoMapView.tsx`](repo-map/snapRepoMapView.tsx.md) | The repo map as a mode of the left sidebar: its lists there, the graph or a text in the middle, what the map tells of a… |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../../components/ui/file-tree.md)
- [`src/frontend/components/ui/snap-view/`](../../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/factory/panel/`](../factory/panel.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../../lib/factory-answers.md)
- [`src/frontend/lib/repo-map/`](../../lib/repo-map.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`repoViews`](repo-map/snapRepoMapView.tsx.md#interface-repoViews) | function | ×1 | ×1 | The map and what agents read of it need host access, the docs a `.docs` folder. | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:29-31` |
| [`toggleRepoMap`](repo-map/snapRepoMapView.tsx.md#interface-toggleRepoMap) | function | ×1 | ×1 | Opens the checkout `repo` at `firstView`, or closes it when it is open. | `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:138-142` |
| [`useRepoDocsFolder`](repo-map/RepoDocs.tsx.md#interface-useRepoDocsFolder) | function | ×1 | ×1 | The `.docs` folder of `repo` (a path or a repository name) without its entries; null while unknown, unmounted or… | `src/frontend/features/pi/repo-map/RepoDocs.tsx:23-28` |

**`repoViews`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:29-31` · function · ×1 files · ×1 uses

```tsx
export function repoViews(hasHostAccess: boolean, hasDocs: boolean): readonly (readonly [RepoView, string])[]
```

The map and what agents read of it need host access, the docs a `.docs` folder.

**`toggleRepoMap`** · `src/frontend/features/pi/repo-map/snapRepoMapView.tsx:138-142` · function · ×1 files · ×1 uses

```tsx
export function toggleRepoMap(repo: string, firstView: RepoView, docsFolder: string | null)
```

Opens the checkout `repo` at `firstView`, or closes it when it is open.

**`useRepoDocsFolder`** · `src/frontend/features/pi/repo-map/RepoDocs.tsx:23-28` · function · ×1 files · ×1 uses

```tsx
export function useRepoDocsFolder(repo: string): FileTreeNode | null
```

The `.docs` folder of `repo` (a path or a repository name) without its entries; null while unknown, unmounted or without one.
