# `src/frontend/lib/domain/files.ts`

Types of browsed folders, worktrees, git and branch changes, and the check whether a file is new since a listing

A file root is a folder of the host registered for browsing in the app. These types name what the backend answers about such folders and about a branch's changes. The new-file check tells a view whether a path it learned about is missing from the tree it already holds.

Consumes:
- The generated API schema for all wire shapes

Provides:
- The registered path of a root node, also while one of its worktrees is shown
- Detection of files created after a folder tree was listed
- The shape of a branch's changes, shared by factory task diffs and thread workspace diffs

Facts:
- A root node's `path` differs from its `mount` while a worktree is shown: use the mount to address the registered root
- A file the tree hides on purpose (ignored, build output) counts as new every time, so refreshing on it does not settle
- Line counts of a changed file are null when there is no text diff
- Only a mount that holds a `.git` folder has worktrees

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/paths.ts`](../paths.ts.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/features/chat/useFilePicker.ts`](../../features/chat/useFilePicker.ts.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](../../features/editor/diff/branchPatch.ts.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../../features/editor/diff/diffTree.tsx.md)
- [`src/frontend/features/editor/diff/useBranchDiff.ts`](../../features/editor/diff/useBranchDiff.ts.md)
- [`src/frontend/features/editor/diff/useDiffScroll.ts`](../../features/editor/diff/useDiffScroll.ts.md)
- [`src/frontend/features/editor/diff/useDrawnRows.ts`](../../features/editor/diff/useDrawnRows.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](../../features/editor/diff/useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/factory/TaskHandoff.tsx`](../../features/factory/TaskHandoff.tsx.md)
- [`src/frontend/features/factory/taskReview.ts`](../../features/factory/taskReview.ts.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useGitStatus.ts`](../../features/navigation/useGitStatus.ts.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](../../features/pi/repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/pi/repo-map/repoWiki.ts`](../../features/pi/repo-map/repoWiki.ts.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../features/pi/useThreadWorkspace.tsx.md)
- [`src/frontend/lib/client/api/factory.ts`](../client/api/factory.ts.md)
- [`src/frontend/lib/client/api/fileroots.ts`](../client/api/fileroots.ts.md)
- [`src/frontend/lib/client/api/git.ts`](../client/api/git.ts.md)
- [`src/frontend/lib/client/api/threadWorkspace.ts`](../client/api/threadWorkspace.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../client/state/resources.ts.md)
- [`src/frontend/lib/domain/projects.ts`](projects.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RootDiffFiles`](#interface-RootDiffFiles) | type | ×9 | ×13 | The changed files of a working tree; a file's line counts are null without a text diff. | `src/frontend/lib/domain/files.ts:55` |
| [`FileTreeNode`](#interface-FileTreeNode) | type | ×8 | ×21 | A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown. | `src/frontend/lib/domain/files.ts:13` |
| [`DiffStart`](#interface-DiffStart) | type | ×6 | ×7 | What a branch's diff starts from: its target branch, or the commit its task or workspace started on. | `src/frontend/lib/domain/files.ts:10` |
| [`BranchChanges`](#interface-BranchChanges) | type | ×4 | ×6 | A branch's changes against its `DiffStart`. | `src/frontend/lib/domain/files.ts:52` |
| [`DiffStatus`](#interface-DiffStatus) | type | ×4 | ×8 |  | `src/frontend/lib/domain/files.ts:49` |
| [`RootFile`](#interface-RootFile) | type | ×4 | ×8 |  | `src/frontend/lib/domain/files.ts:7` |
| [`isFolderNode`](#interface-isFolderNode) | constant | ×3 | ×8 | Whether a tree node can hold others; a folder that was not listed yet has no `children`. | `src/frontend/lib/domain/files.ts:23` |
| [`mountOf`](#interface-mountOf) | constant | ×3 | ×7 |  | `src/frontend/lib/domain/files.ts:15` |
| [`DirectoryListing`](#interface-DirectoryListing) | type | ×2 | ×2 | Subdirectories of `path` on the backend host; `parent` is null at the filesystem root. | `src/frontend/lib/domain/files.ts:42` |
| [`WorktreeList`](#interface-WorktreeList) | type | ×2 | ×2 | A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees. | `src/frontend/lib/domain/files.ts:47` |
| [`Worktree`](#interface-Worktree) | type | ×1 | ×10 |  | `src/frontend/lib/domain/files.ts:44` |
| [`isNewFileIn`](#interface-isNewFileIn) | function | ×1 | ×1 | Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were… | `src/frontend/lib/domain/files.ts:36-39` |

<a id="interface-RootDiffFiles"></a>

**`RootDiffFiles`** · `src/frontend/lib/domain/files.ts:55` · type · ×9 files · ×13 uses

```ts
export type RootDiffFiles
```

The changed files of a working tree; a file's line counts are null without a text diff.

<a id="interface-FileTreeNode"></a>

**`FileTreeNode`** · `src/frontend/lib/domain/files.ts:13` · type · ×8 files · ×21 uses

```ts
export type FileTreeNode
```

A file-root node; a root node's `mount` is the registered mount, its `path` differs when one of its worktrees is shown.

<a id="interface-DiffStart"></a>

**`DiffStart`** · `src/frontend/lib/domain/files.ts:10` · type · ×6 files · ×7 uses

```ts
export type DiffStart
```

What a branch's diff starts from: its target branch, or the commit its task or workspace started on.

<a id="interface-BranchChanges"></a>

**`BranchChanges`** · `src/frontend/lib/domain/files.ts:52` · type · ×4 files · ×6 uses

```ts
export type BranchChanges
```

A branch's changes against its `DiffStart`.

<a id="interface-DiffStatus"></a>

**`DiffStatus`** · `src/frontend/lib/domain/files.ts:49` · type · ×4 files · ×8 uses

```ts
export type DiffStatus
```

<a id="interface-RootFile"></a>

**`RootFile`** · `src/frontend/lib/domain/files.ts:7` · type · ×4 files · ×8 uses

```ts
export type RootFile
```

<a id="interface-isFolderNode"></a>

**`isFolderNode`** · `src/frontend/lib/domain/files.ts:23` · constant · ×3 files · ×8 uses

```ts
export const isFolderNode
```

Whether a tree node can hold others; a folder that was not listed yet has no `children`.

<a id="interface-mountOf"></a>

**`mountOf`** · `src/frontend/lib/domain/files.ts:15` · constant · ×3 files · ×7 uses

```ts
export const mountOf
```

<a id="interface-DirectoryListing"></a>

**`DirectoryListing`** · `src/frontend/lib/domain/files.ts:42` · type · ×2 files · ×2 uses

```ts
export type DirectoryListing
```

Subdirectories of `path` on the backend host; `parent` is null at the filesystem root.

<a id="interface-WorktreeList"></a>

**`WorktreeList`** · `src/frontend/lib/domain/files.ts:47` · type · ×2 files · ×2 uses

```ts
export type WorktreeList
```

A mount's worktrees; `is_clone`: the mount holds a `.git` folder, only clones have worktrees.

<a id="interface-Worktree"></a>

**`Worktree`** · `src/frontend/lib/domain/files.ts:44` · type · ×1 files · ×10 uses

```ts
export type Worktree
```

<a id="interface-isNewFileIn"></a>

**`isNewFileIn`** · `src/frontend/lib/domain/files.ts:36-39` · function · ×1 files · ×1 uses

```ts
export function isNewFileIn(folders: ListedFolder[], path: string): boolean
```

Whether `path` lies below one of `folders` without being in their listed trees yet: a file created since they were listed.
A file the tree hides on purpose (ignored, build output) counts as new every time.
