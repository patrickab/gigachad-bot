# `src/frontend/features/pi/repo-map/RepoDocs.tsx`

The wiki of a repository's `.docs`: the list of its pages for the sidebar, and one page for the middle. A link to…

## Directory

- [`src/frontend/features/pi/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../../../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/features/pi/frontThread.ts`](../frontThread.ts.md)
- [`src/frontend/features/pi/repo-map/repoWiki.ts`](repoWiki.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTopBar.tsx`](../PiTopBar.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](snapRepoMapView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useRepoDocsFolder`](#interface-useRepoDocsFolder) | function | ×2 | ×2 | The `.docs` folder of `repo` (a path or a repository name) without its entries; null while unknown, unmounted or… | `src/frontend/features/pi/repo-map/RepoDocs.tsx:23-28` |
| [`RepoDocsList`](#interface-RepoDocsList) | function | ×1 | ×1 | `page` "" stands for the first page. | `src/frontend/features/pi/repo-map/RepoDocs.tsx:58-71` |
| [`RepoDocPage`](#interface-RepoDocPage) | function | ×0 | ×0 | `page` "" stands for the first page. The list beside it keeps the listing current. | `src/frontend/features/pi/repo-map/RepoDocs.tsx:74-96` |

<a id="interface-useRepoDocsFolder"></a>

**`useRepoDocsFolder`** · `src/frontend/features/pi/repo-map/RepoDocs.tsx:23-28` · function · ×2 files · ×2 uses

```tsx
export function useRepoDocsFolder(repo: string): FileTreeNode | null
```

The `.docs` folder of `repo` (a path or a repository name) without its entries; null while unknown, unmounted or without one.

<a id="interface-RepoDocsList"></a>

**`RepoDocsList`** · `src/frontend/features/pi/repo-map/RepoDocs.tsx:58-71` · function · ×1 files · ×1 uses

```tsx
export function RepoDocsList({ docsFolder, page, onOpen }: { docsFolder: string; page: string | null; onOpen: (page: string) => void })
```

`page` "" stands for the first page.

<a id="interface-RepoDocPage"></a>

**`RepoDocPage`** · `src/frontend/features/pi/repo-map/RepoDocs.tsx:74-96` · function · ×0 files · ×0 uses

```tsx
export function RepoDocPage({ docsFolder, page, onOpen }: { docsFolder: string; page: string; onOpen: (page: string) => void })
```

`page` "" stands for the first page. The list beside it keeps the listing current.
