# `src/frontend/features/editor/diff/BranchDiff.tsx`

A branch's diff (a factory task's, a thread workspace's): its changed files in a sidebar card beside per-file diff…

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
