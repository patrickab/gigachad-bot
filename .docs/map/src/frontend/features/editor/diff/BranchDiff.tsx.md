# `src/frontend/features/editor/diff/BranchDiff.tsx`

Read-only diff view of a branch (factory task or thread workspace) with a file tree and line comments

Shows what a branch changed in the same layout as the editor's folder diff, so a person can review a factory task or a thread workspace. It only displays: the caller fetches and parses the diff, owns the pending comments and sends the review.

Consumes:
- Files already parsed from the branch's diff text; undefined means the first read is still running
- A review session from the caller: notes by path, the open draft, edit actions and the patches used to anchor a selection

Provides:
- Selecting code offers a comment anchored to its line, handed to the caller as a new draft
- Comments whose file left the diff stay visible under the file tree, marked outdated

Invariants:
- The review's `patches` must match the shown files: selections are anchored through `patches`, while sections render each file's own patch

Facts:
- It has no send button and no Neovim editing, unlike the folder diff viewer; the layout is otherwise duplicated there, so a layout change usually concerns both files
- `root` only labels the tree, it is not used to read anything

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/components/ui/SelectionBubble.tsx`](../../../components/ui/SelectionBubble.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/columnResize.tsx`](../../../components/ui/columnResize.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](branchPatch.ts.md)
- [`src/frontend/features/editor/diff/diffSelection.ts`](diffSelection.ts.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](diffTree.tsx.md)
- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useDiffLayout.ts`](useDiffLayout.ts.md)
- [`src/frontend/features/editor/diff/useDiffScroll.ts`](useDiffScroll.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/hooks/useSelectionAction.ts`](../../../hooks/useSelectionAction.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](../../factory/TaskView.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../pi/useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchDiff`](#interface-BranchDiff) | function | ×2 | ×2 | A branch's changes as the editor's diff view shows a checkout's: the changed files as a tree, one section per file,… | `src/frontend/features/editor/diff/BranchDiff.tsx:48-113` |
| [`BranchDiffReview`](#interface-BranchDiffReview) | interface | ×0 | ×0 | The pending review comments, the open draft and what edits them, from a review session (e.g. `useTaskReview`). | `src/frontend/features/editor/diff/BranchDiff.tsx:28-34` |

<a id="interface-BranchDiff"></a>

**`BranchDiff`** · `src/frontend/features/editor/diff/BranchDiff.tsx:48-113` · function · ×2 files · ×2 uses

```tsx
export function BranchDiff({ files, root, review }: { files: BranchDiffFile[] | undefined; root: string; review: BranchDiffReview })
```

A branch's changes as the editor's diff view shows a checkout's: the changed files as a tree, one section per file,
unified or split, laid out like `DiffViewer`. `files` come parsed by `parseBranchDiff` (undefined while the first read runs).

- `root` names the branch in the tree's label
- Selected code offers a comment on its line; comments show under their line, those whose line or file left the diff
  above their file or under the tree

<a id="interface-BranchDiffReview"></a>

**`BranchDiffReview`** · `src/frontend/features/editor/diff/BranchDiff.tsx:28-34` · interface · ×0 files · ×0 uses

```tsx
export interface BranchDiffReview
```

The pending review comments, the open draft and what edits them, from a review session (e.g. `useTaskReview`).
