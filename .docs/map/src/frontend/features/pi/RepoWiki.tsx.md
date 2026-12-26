# `src/frontend/features/pi/RepoWiki.tsx`

Wiki view of a repository's .docs folder: a page tree beside the selected page rendered as markdown.

Lets the user read a repository's documentation next to the agent thread working in it. It opens from the repository label in a Pi composer and takes the tab's file panel, where documents open.

Consumes:
- The shared tree of mounted files, in which the repository's .docs folder is looked up
- The list of repositories, to resolve a repository name to its folder; an absolute path is taken as the folder itself

Provides:
- The .docs folder of a repository, or null while the tree loads, when it is not mounted or when it has none
- The wiki panel itself

State:
- The selected page lives in the component; the folders open in the tree are a device setting per .docs folder

Facts:
- A link to another wiki page switches the page here; any other local link opens as a file in the same panel, which replaces the wiki
- Selecting a page through a link opens the folders above it, else its row in the tree would stay hidden
- The first page is module-map.md when present, else the first page of the tree

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/repoWiki.ts`](repoWiki.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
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
| [`RepoWikiPanel`](#interface-RepoWikiPanel) | function | ×1 | ×1 | The wiki of `docsFolder` in the tab's file panel; its pages are listed once it opens. | `src/frontend/features/pi/RepoWiki.tsx:51-62` |
| [`useRepoDocsFolder`](#interface-useRepoDocsFolder) | function | ×1 | ×1 | The `.docs` folder of `repo` (a path or a repository name) without its entries, null while unknown or when it has none. | `src/frontend/features/pi/RepoWiki.tsx:25-30` |

<a id="interface-RepoWikiPanel"></a>

**`RepoWikiPanel`** · `src/frontend/features/pi/RepoWiki.tsx:51-62` · function · ×1 files · ×1 uses

```tsx
export function RepoWikiPanel({ docsFolder, onClose }: { docsFolder: FileTreeNode; onClose: () => void })
```

The wiki of `docsFolder` in the tab's file panel; its pages are listed once it opens.

<a id="interface-useRepoDocsFolder"></a>

**`useRepoDocsFolder`** · `src/frontend/features/pi/RepoWiki.tsx:25-30` · function · ×1 files · ×1 uses

```tsx
export function useRepoDocsFolder(repo: string): FileTreeNode | null
```

The `.docs` folder of `repo` (a path or a repository name) without its entries, null while unknown or when it has none.
