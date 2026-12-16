# `src/frontend/features/factory/TaskDiff.tsx`

A factory task's diff: its changed files in a sidebar card beside per-file diff sections with review comments. Works…

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/SelectionBubble.tsx`](../../components/ui/SelectionBubble.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/columnResize.tsx`](../../components/ui/columnResize.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](../editor/diff/FileSection.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](../editor/diff/ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/diff/diffSelection.ts`](../editor/diff/diffSelection.ts.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../editor/diff/diffTree.tsx.md)
- [`src/frontend/features/editor/diff/review.ts`](../editor/diff/review.ts.md)
- [`src/frontend/features/editor/diff/useDiffLayout.ts`](../editor/diff/useDiffLayout.ts.md)
- [`src/frontend/features/editor/diff/useDiffScroll.ts`](../editor/diff/useDiffScroll.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](../editor/diff/useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/factory/useTaskDiff.ts`](useTaskDiff.ts.md)
- [`src/frontend/hooks/useSelectionAction.ts`](../../hooks/useSelectionAction.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskDiff`](#interface-TaskDiff) | function | ×1 | ×1 | A task's changes as the editor's diff view shows a checkout's: the changed files as a tree, one section per file,… | `src/frontend/features/factory/TaskDiff.tsx:48-113` |
| [`TaskDiffReview`](#interface-TaskDiffReview) | interface | ×0 | ×0 | The pending review comments of the task, the open draft and what edits them, from `useTaskReview`. | `src/frontend/features/factory/TaskDiff.tsx:28-34` |

<a id="interface-TaskDiff"></a>

**`TaskDiff`** · `src/frontend/features/factory/TaskDiff.tsx:48-113` · function · ×1 files · ×1 uses

```tsx
export function TaskDiff({ files, root, review }: { files: TaskDiffFile[] | undefined; root: string; review: TaskDiffReview })
```

A task's changes as the editor's diff view shows a checkout's: the changed files as a tree, one section per file,
unified or split, laid out like `DiffViewer`. `files` come parsed from `useTaskDiff` (undefined while the first read runs).

- `root` names the task's branch in the tree's label
- Selected code offers a comment on its line; comments show under their line, those whose line or file left the diff
  above their file or under the tree

<a id="interface-TaskDiffReview"></a>

**`TaskDiffReview`** · `src/frontend/features/factory/TaskDiff.tsx:28-34` · interface · ×0 files · ×0 uses

```tsx
export interface TaskDiffReview
```

The pending review comments of the task, the open draft and what edits them, from `useTaskReview`.
