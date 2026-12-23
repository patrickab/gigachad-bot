# `src/frontend/features/editor/diff`

?

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`BranchDiff.tsx`](diff/BranchDiff.tsx.md)               | A branch's diff (a factory task's, a thread workspace's): its changed files in a sidebar card beside per-file diff… |
| [`DiffViewer.tsx`](diff/DiffViewer.tsx.md)               | The workspace's folder diff: changed files, inline line notes and the review they form. |
| [`FileSection.tsx`](diff/FileSection.tsx.md)             | ? |
| [`LazyDiffViewer.ts`](diff/LazyDiffViewer.ts.md)         | ? |
| [`ReviewAnnotations.tsx`](diff/ReviewAnnotations.tsx.md) | ? |
| [`branchPatch.ts`](diff/branchPatch.ts.md)               | A branch's changes as the diff components show them: one unified diff with per-file line counts (a factory task's, a… |
| [`diffSelection.ts`](diff/diffSelection.ts.md)           | ? |
| [`diffTree.tsx`](diff/diffTree.tsx.md)                   | ? |
| [`review.ts`](diff/review.ts.md)                         | ? |
| [`useDiffLayout.ts`](diff/useDiffLayout.ts.md)           | ? |
| [`useDiffNeovim.ts`](diff/useDiffNeovim.ts.md)           | Opens one changed file of a root in Neovim against HEAD, from the diff view. |
| [`useDiffScroll.ts`](diff/useDiffScroll.ts.md)           | ? |
| [`useReviewSession.ts`](diff/useReviewSession.ts.md)     | A diff's review session: persisted line notes, the open draft, and delivery of the formatted review to a target or the… |
| [`useRootDiff.ts`](diff/useRootDiff.ts.md)               | Polls the changed files of a root and fetches each file's patch whenever its stamp changes. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/factory/`](../factory.md)
- [`src/frontend/features/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchDiffFile`](diff/branchPatch.ts.md#interface-BranchDiffFile) | interface | ×4 | ×8 | One file of a branch's diff, shaped like a changed file of a root diff. | `src/frontend/features/editor/diff/branchPatch.ts:11-20` |
| [`BranchDiff`](diff/BranchDiff.tsx.md#interface-BranchDiff) | function | ×2 | ×2 | A branch's changes as the editor's diff view shows a checkout's: the changed files as a tree, one section per file,… | `src/frontend/features/editor/diff/BranchDiff.tsx:48-113` |
| [`FilePatch`](diff/useRootDiff.ts.md#interface-FilePatch) | type | ×2 | ×2 |  | `src/frontend/features/editor/diff/useRootDiff.ts:9` |
| [`ReviewTarget`](diff/useReviewSession.ts.md#interface-ReviewTarget) | type | ×2 | ×2 | Review delivery callback and receiver availability, `format` replaces `formatReview` as the sent text. | `src/frontend/features/editor/diff/useReviewSession.ts:14` |
| [`formatBranchReview`](diff/branchPatch.ts.md#interface-formatBranchReview) | function | ×2 | ×2 | The message of a review: a first line, then one block per comment in path and line order: `path:line`, the quoted line… | `src/frontend/features/editor/diff/branchPatch.ts:83-91` |
| [`parseBranchDiff`](diff/branchPatch.ts.md#interface-parseBranchDiff) | function | ×2 | ×2 | The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the diff… | `src/frontend/features/editor/diff/branchPatch.ts:59-71` |
| [`useReviewSession`](diff/useReviewSession.ts.md#interface-useReviewSession) | function | ×2 | ×2 | Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard. | `src/frontend/features/editor/diff/useReviewSession.ts:29-81` |
| [`LazyDiffViewer`](diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surface in the start page's… | `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` |

**`BranchDiffFile`** · `src/frontend/features/editor/diff/branchPatch.ts:11-20` · interface · ×4 files · ×8 uses

```ts
export interface BranchDiffFile
```

One file of a branch's diff, shaped like a changed file of a root diff.

**`BranchDiff`** · `src/frontend/features/editor/diff/BranchDiff.tsx:48-113` · function · ×2 files · ×2 uses

```tsx
export function BranchDiff({ files, root, review }: { files: BranchDiffFile[] | undefined; root: string; review: BranchDiffReview })
```

A branch's changes as the editor's diff view shows a checkout's: the changed files as a tree, one section per file,
unified or split, laid out like `DiffViewer`. `files` come parsed by `parseBranchDiff` (undefined while the first read runs).

- `root` names the branch in the tree's label
- Selected code offers a comment on its line; comments show under their line, those whose line or file left the diff
  above their file or under the tree

**`FilePatch`** · `src/frontend/features/editor/diff/useRootDiff.ts:9` · type · ×2 files · ×2 uses

```ts
export type FilePatch
```

**`ReviewTarget`** · `src/frontend/features/editor/diff/useReviewSession.ts:14` · type · ×2 files · ×2 uses

```ts
export type ReviewTarget
```

Review delivery callback and receiver availability, `format` replaces `formatReview` as the sent text.

**`formatBranchReview`** · `src/frontend/features/editor/diff/branchPatch.ts:83-91` · function · ×2 files · ×2 uses

```ts
export function formatBranchReview(notes: readonly ReviewNote[]): string
```

The message of a review: a first line, then one block per comment in path and line order: `path:line`, the quoted
line as a fenced snippet, the comment. A comment keeps the line it was written on, also when the diff moved since.

**`parseBranchDiff`** · `src/frontend/features/editor/diff/branchPatch.ts:59-71` · function · ×2 files · ×2 uses

```ts
export function parseBranchDiff({ diff, files }: Pick<FactoryTaskDiff, "diff" | "files">, previous: readonly BranchDiffFile[] = []): BranchDiffFile[]
```

The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the
diff without renames, so one path names one section). A file equal to one in `previous` (path, counts, section) is
that same object, so its rendered lines are not rebuilt.

**`useReviewSession`** · `src/frontend/features/editor/diff/useReviewSession.ts:29-81` · function · ×2 files · ×2 uses

```ts
export function useReviewSession(root: string, review: ReviewTarget | undefined, files: RootDiffFiles["files"], patches: Record<string, FilePatch>)
```

Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard.

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyDiffViewer
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surface in the start page's bundle.
