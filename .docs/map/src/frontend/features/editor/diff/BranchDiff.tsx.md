# `src/frontend/features/editor/diff/BranchDiff.tsx`

Diff view of a branch (factory task or thread workspace) with line comments, without file editing

Lets a person review what a factory task or a thread workspace changed. It hands the caller's files and review to `DiffSurface`, which draws the view; the caller fetches and parses the diff, owns the pending comments and sends the review.

Consumes:
- Files already parsed from the branch's diff text; undefined means the first read is still running
- A review session from the caller: notes by path, the open draft, edit actions and the patches

Provides:
- The diff view without Neovim editing and without a send footer

Invariants:
- The review's `patches` must hold each shown file's patch: sections render and anchor selections from `patches`, not from the file's own `patch`

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/components/content/passages/Passages.tsx`](../../../components/content/passages/Passages.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](branchPatch.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/LazyDiffViewer.ts`](LazyDiffViewer.ts.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../factory/TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchDiff`](#interface-BranchDiff) | function | ×1 | ×1 | A branch's changes. `files` come parsed by `parseBranchDiff` (undefined while the first read runs), `root` names the… | `src/frontend/features/editor/diff/BranchDiff.tsx:14-21` |
| [`BranchDiffReview`](#interface-BranchDiffReview) | type | ×0 | ×0 | The pending review comments, the open draft and what edits them, as `useBranchReview` answers them. | `src/frontend/features/editor/diff/BranchDiff.tsx:11` |

<a id="interface-BranchDiff"></a>

**`BranchDiff`** · `src/frontend/features/editor/diff/BranchDiff.tsx:14-21` · function · ×1 files · ×1 uses

```tsx
export function BranchDiff({ files, root, review, renderAsk, onClose, isShown, start }: {
  files: BranchDiffFile[] | undefined; root: string; review: BranchDiffReview; renderAsk?: (props: AskProps) => ReactNode; onClose?: () => void
  /** As in `DiffSurface`. */
  isShown?: boolean
  start?: DiffStartChoice
})
```

A branch's changes. `files` come parsed by `parseBranchDiff` (undefined while the first read runs), `root` names the branch.

<a id="interface-BranchDiffReview"></a>

**`BranchDiffReview`** · `src/frontend/features/editor/diff/BranchDiff.tsx:11` · type · ×0 files · ×0 uses

```tsx
export type BranchDiffReview
```

The pending review comments, the open draft and what edits them, as `useBranchReview` answers them.
