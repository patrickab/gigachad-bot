# `src/frontend/features/mobile/files/FileBrowser.tsx`

The phone's files screens: mounted folders and projects, one folder's entries, one project's documents, and search.

Consumes:
- The mounts' whole file tree, the flat list of all mounted files, and projects with their documents

Provides:
- Folder browsing with breadcrumbs and a fuzzy file search, ranked in the browser

Facts:
- The home and folder screens load the whole tree of every mount and read it again on each mount of the screen
- The flat file list is read only once a search is typed

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../../lib/domain/projects.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/fuzzy.ts`](../../../lib/fuzzy.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/files/page.tsx`](../../../app/m/files/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FilesHome`](#interface-FilesHome) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:83-100` |
| [`FolderScreen`](#interface-FolderScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:117-123` |
| [`ProjectScreen`](#interface-ProjectScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/FileBrowser.tsx:153-177` |
| [`findNode`](#interface-findNode) | function | ×0 | ×0 | The node at `path` below `nodes`. | `src/frontend/features/mobile/files/FileBrowser.tsx:45-51` |
| [`openFileHref`](#interface-openFileHref) | function | ×0 | ×0 | Where a file opens: a canvas and a diagram in their viewers, a workbench document with its preview and agent, anything… | `src/frontend/features/mobile/files/FileBrowser.tsx:38-42` |

<a id="interface-FilesHome"></a>

**`FilesHome`** · `src/frontend/features/mobile/files/FileBrowser.tsx:83-100` · function · ×1 files · ×1 uses

```tsx
export function FilesHome()
```

<a id="interface-FolderScreen"></a>

**`FolderScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:117-123` · function · ×1 files · ×1 uses

```tsx
export function FolderScreen({ path }: { path: string })
```

<a id="interface-ProjectScreen"></a>

**`ProjectScreen`** · `src/frontend/features/mobile/files/FileBrowser.tsx:153-177` · function · ×1 files · ×1 uses

```tsx
export function ProjectScreen({ slug }: { slug: string })
```

<a id="interface-findNode"></a>

**`findNode`** · `src/frontend/features/mobile/files/FileBrowser.tsx:45-51` · function · ×0 files · ×0 uses

```tsx
export function findNode(nodes: readonly FileTreeNode[], path: string): FileTreeNode | undefined
```

The node at `path` below `nodes`.

<a id="interface-openFileHref"></a>

**`openFileHref`** · `src/frontend/features/mobile/files/FileBrowser.tsx:38-42` · function · ×0 files · ×0 uses

```tsx
export function openFileHref(path: string): string
```

Where a file opens: a canvas and a diagram in their viewers, a workbench document with its preview and agent, anything else in the file view.
