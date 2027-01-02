# `src/frontend/features/mobile/files/FileBrowser.tsx`

The phone's files screens: mounted folders and projects, one folder's entries, one project's documents, and search.

Consumes:
- The mounts' tree with only the opened folders listed, and projects with their documents
- The backend's file search, which ranks the files of all mounts or of one folder
- Whether the backend config denies this login host access

Provides:
- Folder browsing with breadcrumbs, also for a folder in a worktree of a mount
- File search whose hits come ranked from the host
- The rule for where a file opens; a diagram's view is told the screen that listed it, so Back returns there
- For a login without host access: no new-session buttons, and a file row of a workbench document opens in the plain file view, as the backend refuses such a login the workbench
- Starts `open_file` on a file row's tap, with the path its view gets, and records `search_files`

Facts:
- The folder screen asks the tree with its own path expanded, so other folders arrive without children; a folder is told apart by its node type
- Focusing the search field sends a blank query, which only makes the host prepare its file listing
- The hits of the previous query stay on screen until those of the current one arrive
- Typing is debounced by `useDebouncedSearch`; an aborted request is dropped in the browser

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/hooks/useDebouncedSearch.ts`](../../../hooks/useDebouncedSearch.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../../lib/domain/projects.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/files/page.tsx`](../../../app/m/files/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FilesHome`](#interface-FilesHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:109-127` |
| [`FolderScreen`](#interface-FolderScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:144-152` |
| [`ProjectScreen`](#interface-ProjectScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:184-210` |
| [`findNode`](#interface-findNode) | function | ×0 | ×0 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:46-52` |
| [`openFileHref`](#interface-openFileHref) | function | ×0 | ×0 | Where a file opens: a canvas and a diagram in their viewers, a workbench document with its preview and agent, anything… | `src/frontend/features/mobile/files/FileBrowser.tsx:37-44` |

<a id="interface-FilesHome"></a>

**`FilesHome`** · `src/frontend/features/mobile/files/FileBrowser.tsx:109-127` · function · ×1 files · ×1 uses

```tsx
export function FilesHome()
```

<a id="interface-FolderScreen"></a>

**`FolderScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:144-152` · function · ×1 files · ×1 uses

```tsx
export function FolderScreen({ path }: { path: string })
```

<a id="interface-ProjectScreen"></a>

**`ProjectScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:184-210` · function · ×1 files · ×1 uses

```tsx
export function ProjectScreen({ slug }: { slug: string })
```

<a id="interface-findNode"></a>

**`findNode`** · `src/frontend/features/mobile/files/FileBrowser.tsx:46-52` · function · ×0 files · ×0 uses

```tsx
export function findNode(nodes: readonly FileTreeNode[], path: string): FileTreeNode | undefined
```

<a id="interface-openFileHref"></a>

**`openFileHref`** · `src/frontend/features/mobile/files/FileBrowser.tsx:37-44` · function · ×0 files · ×0 uses

```tsx
export function openFileHref(path: string, openedFrom: string): string
```

Where a file opens: a canvas and a diagram in their viewers, a workbench document with its preview and agent, anything else in the file view. `openedFrom` is the href of the screen that lists it.
