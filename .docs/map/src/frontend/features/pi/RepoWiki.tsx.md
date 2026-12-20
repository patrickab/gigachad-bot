# `src/frontend/features/pi/RepoWiki.tsx`

The wiki view of a repository's `.docs` (./repoWiki): opened from the repo label in a Pi composer (./PiTopBar), shown…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/repoWiki.ts`](repoWiki.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RepoWikiPanel`](#interface-RepoWikiPanel) | function | ×1 | ×1 | `docsFolder`'s pages in the tab's file panel: the tree beside the selected page. | `src/frontend/features/pi/RepoWiki.tsx:54-89` |
| [`useRepoDocsFolder`](#interface-useRepoDocsFolder) | function | ×1 | ×1 | The `.docs` folder of `repo` (a path or a repository name), null while unknown or when it has none. | `src/frontend/features/pi/RepoWiki.tsx:28-33` |

<a id="interface-RepoWikiPanel"></a>

**`RepoWikiPanel`** · `src/frontend/features/pi/RepoWiki.tsx:54-89` · function · ×1 files · ×1 uses

```tsx
export function RepoWikiPanel({ docsFolder, onClose }: { docsFolder: FileTreeNode; onClose: () => void })
```

`docsFolder`'s pages in the tab's file panel: the tree beside the selected page.

<a id="interface-useRepoDocsFolder"></a>

**`useRepoDocsFolder`** · `src/frontend/features/pi/RepoWiki.tsx:28-33` · function · ×1 files · ×1 uses

```tsx
export function useRepoDocsFolder(repo: string): FileTreeNode | null
```

The `.docs` folder of `repo` (a path or a repository name), null while unknown or when it has none.
