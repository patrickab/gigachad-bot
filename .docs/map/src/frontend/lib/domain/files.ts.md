# `src/frontend/lib/domain/files.ts`

?

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/paths.ts`](../paths.ts.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../../features/editor/diff/diffTree.tsx.md)
- [`src/frontend/features/editor/diff/useDiffScroll.ts`](../../features/editor/diff/useDiffScroll.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](../../features/editor/diff/useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/factory/useTaskDiff.ts`](../../features/factory/useTaskDiff.ts.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useGitStatus.ts`](../../features/navigation/useGitStatus.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/repoWiki.ts`](../../features/pi/repoWiki.ts.md)
- [`src/frontend/lib/backend/api/fileroots.ts`](../backend/api/fileroots.ts.md)
- [`src/frontend/lib/backend/api/git.ts`](../backend/api/git.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../backend/resources.ts.md)
- [`src/frontend/lib/domain/projects.ts`](projects.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileTreeNode`](#interface-FileTreeNode) | interface | ×6 | ×13 |  | `src/frontend/lib/domain/files.ts:8-15` |
| [`DiffStatus`](#interface-DiffStatus) | type | ×5 | ×6 |  | `src/frontend/lib/domain/files.ts:67` |
| [`RootDiffFiles`](#interface-RootDiffFiles) | interface | ×5 | ×6 |  | `src/frontend/lib/domain/files.ts:69-72` |
| [`mountOf`](#interface-mountOf) | constant | ×4 | ×8 | Registered path of a file-root node: its mount when set, else its own path. | `src/frontend/lib/domain/files.ts:18` |
| [`RootFile`](#interface-RootFile) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/files.ts:3-6` |
| [`DirectoryListing`](#interface-DirectoryListing) | interface | ×2 | ×2 | Subdirectories of `path` on the backend host; `parent` is null at the filesystem root. | `src/frontend/lib/domain/files.ts:43-47` |
| [`Worktree`](#interface-Worktree) | interface | ×1 | ×4 |  | `src/frontend/lib/domain/files.ts:49-56` |
| [`WorktreeList`](#interface-WorktreeList) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/files.ts:58-65` |
| [`isNewFileIn`](#interface-isNewFileIn) | function | ×1 | ×1 | Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were… | `src/frontend/lib/domain/files.ts:37-40` |

<a id="interface-FileTreeNode"></a>

**`FileTreeNode`** · `src/frontend/lib/domain/files.ts:8-15` · interface · ×6 files · ×13 uses

```ts
export interface FileTreeNode
```

<a id="interface-DiffStatus"></a>

**`DiffStatus`** · `src/frontend/lib/domain/files.ts:67` · type · ×5 files · ×6 uses

```ts
export type DiffStatus
```

<a id="interface-RootDiffFiles"></a>

**`RootDiffFiles`** · `src/frontend/lib/domain/files.ts:69-72` · interface · ×5 files · ×6 uses

```ts
export interface RootDiffFiles
```

<a id="interface-mountOf"></a>

**`mountOf`** · `src/frontend/lib/domain/files.ts:18` · constant · ×4 files · ×8 uses

```ts
export const mountOf
```

Registered path of a file-root node: its mount when set, else its own path.

<a id="interface-RootFile"></a>

**`RootFile`** · `src/frontend/lib/domain/files.ts:3-6` · interface · ×3 files · ×5 uses

```ts
export interface RootFile
```

<a id="interface-DirectoryListing"></a>

**`DirectoryListing`** · `src/frontend/lib/domain/files.ts:43-47` · interface · ×2 files · ×2 uses

```ts
export interface DirectoryListing
```

Subdirectories of `path` on the backend host; `parent` is null at the filesystem root.

<a id="interface-Worktree"></a>

**`Worktree`** · `src/frontend/lib/domain/files.ts:49-56` · interface · ×1 files · ×4 uses

```ts
export interface Worktree
```

<a id="interface-WorktreeList"></a>

**`WorktreeList`** · `src/frontend/lib/domain/files.ts:58-65` · interface · ×1 files · ×1 uses

```ts
export interface WorktreeList
```

<a id="interface-isNewFileIn"></a>

**`isNewFileIn`** · `src/frontend/lib/domain/files.ts:37-40` · function · ×1 files · ×1 uses

```ts
export function isNewFileIn(folders: ListedFolder[], path: string): boolean
```

Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were listed.
A file the tree hides on purpose (ignored, build output) counts as new every time.
