# `src/frontend/features/editor/diff`

Code review views: show changed files as a diff, take comments on lines and send them as one review.

A person uses these views to check what an agent or they themselves changed, and to hand comments back. There are two: the folder diff shows a git checkout's uncommitted changes live and can open a file in Neovim, and the branch diff shows what a factory task (background agent work) or a thread workspace changed.

The folder diff polls the backend for changed files and fetches a file's patch again when the backend's fingerprint of the file changed; the branch diff gets its files from its caller, parsed by `branchPatch.ts`, which also marks those the backend left out of the diff as too large to show. Both render each file through `FileSection.tsx`, and a text selection becomes a comment anchored to a line. Because the code keeps changing during a review, `review.ts` finds the line again by its text and neighbours and marks a comment as outdated when it cannot. `useReviewSession.ts` keeps pending comments in the browser and sends them to the receiver the caller names, or copies them to the clipboard; after a failed send they stay. The message is worded by `review.ts` for the folder diff and by `branchPatch.ts` for the branch diff.

## Boundaries

- Both diff views are loaded through `LazyDiffViewer.ts`; only code that is itself loaded on demand, such as the factory's task view, imports one statically, and lint refuses it elsewhere
- Who receives a review is supplied by the caller; nothing here sends to a factory task or an agent thread itself

## Where to change

- Change the layout or toolbar of the diff in both views: `src/frontend/features/editor/diff/BranchDiff.tsx`, `src/frontend/features/editor/diff/DiffViewer.tsx`
- Change the text an agent receives as a review: `src/frontend/features/editor/diff/branchPatch.ts`, `src/frontend/features/editor/diff/review.ts`
- Change how a comment finds its line after the code moved: `src/frontend/features/editor/diff/review.ts`
- Change what can be selected for a comment: `src/frontend/features/editor/diff/FileSection.tsx`, `src/frontend/features/editor/diff/diffSelection.ts`
- Change how often the folder diff refreshes: `src/frontend/features/editor/diff/useRootDiff.ts`

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`BranchDiff.tsx`](diff/BranchDiff.tsx.md)               | Read-only diff view of a branch (factory task or thread workspace) with a file tree and line comments |
| [`DiffViewer.tsx`](diff/DiffViewer.tsx.md)               | Folder diff view of a git checkout: changed files, line notes, sending the review, editing a file in Neovim |
| [`FileSection.tsx`](diff/FileSection.tsx.md)             | Renders one file of a diff, unified or side by side, with its review notes under their lines |
| [`LazyDiffViewer.ts`](diff/LazyDiffViewer.ts.md)         | Loads the code review views (folder diff, branch diff) on demand, in the browser only |
| [`ReviewAnnotations.tsx`](diff/ReviewAnnotations.tsx.md) | Shows review notes and the note editor below a diff line, with edit and delete |
| [`branchPatch.ts`](diff/branchPatch.ts.md)               | Parses a branch's diff from the backend into files for the diff view, and writes the text of its review |
| [`diffSelection.ts`](diff/diffSelection.ts.md)           | Turns the browser's text selection in a diff into the anchor of a review note |
| [`diffTree.tsx`](diff/diffTree.tsx.md)                   | The changed-files tree of the diff views, with git status, line counts, note counts and totals |
| [`review.ts`](diff/review.ts.md)                         | Review notes on diff lines: anchoring, finding the line again after changes, storage and review text |
| [`useDiffLayout.ts`](diff/useDiffLayout.ts.md)           | Decides whether a diff is shown unified or side by side, from the user's setting and the pane width |
| [`useDiffNeovim.ts`](diff/useDiffNeovim.ts.md)           | Opens a changed file in Neovim against its committed version, saves it and follows changes on disk |
| [`useDiffScroll.ts`](diff/useDiffScroll.ts.md)           | Keeps the selected file of a diff in step with scrolling, and jumps to files and review notes |
| [`useReviewSession.ts`](diff/useReviewSession.ts.md)     | Runs a diff's review: pending notes, the open draft, and sending the review to a receiver or the clipboard |
| [`useRootDiff.ts`](diff/useRootDiff.ts.md)               | Keeps the changed files and patches of a git checkout up to date by polling the backend |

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
- [`src/frontend/features/mobile/review/`](../mobile/review.md)
- [`src/frontend/features/mobile/thread/`](../mobile/thread.md)
- [`src/frontend/features/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchDiffFile`](diff/branchPatch.ts.md#interface-BranchDiffFile) | interface | ×6 | ×14 | One file of a branch's diff, shaped like a changed file of a root diff. | `src/frontend/features/editor/diff/branchPatch.ts:11-20` |
| [`useReviewSession`](diff/useReviewSession.ts.md#interface-useReviewSession) | function | ×4 | ×4 | Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard. | `src/frontend/features/editor/diff/useReviewSession.ts:29-81` |
| [`formatBranchReview`](diff/branchPatch.ts.md#interface-formatBranchReview) | function | ×3 | ×3 | The message of a review: a first line, then one block per comment in path and line order: `path:line`, the quoted line… | `src/frontend/features/editor/diff/branchPatch.ts:83-91` |
| [`parseBranchDiff`](diff/branchPatch.ts.md#interface-parseBranchDiff) | function | ×3 | ×3 | The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the diff… | `src/frontend/features/editor/diff/branchPatch.ts:59-71` |
| [`FilePatch`](diff/useRootDiff.ts.md#interface-FilePatch) | type | ×2 | ×2 |  | `src/frontend/features/editor/diff/useRootDiff.ts:9` |
| [`ReviewTarget`](diff/useReviewSession.ts.md#interface-ReviewTarget) | type | ×2 | ×2 | Review delivery callback and receiver availability, `format` replaces `formatReview` as the sent text. | `src/frontend/features/editor/diff/useReviewSession.ts:14` |
| [`BranchDiff`](diff/BranchDiff.tsx.md#interface-BranchDiff) | function | ×1 | ×1 | A branch's changes as the editor's diff view shows a checkout's: the changed files as a tree, one section per file,… | `src/frontend/features/editor/diff/BranchDiff.tsx:51-116` |
| [`Draft`](diff/useReviewSession.ts.md#interface-Draft) | type | ×1 | ×1 | New note when noteId is null, otherwise an existing note. | `src/frontend/features/editor/diff/useReviewSession.ts:17` |
| [`LazyBranchDiff`](diff/LazyDiffViewer.ts.md#interface-LazyBranchDiff) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:12-15` |
| [`LazyDiffViewer`](diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surfaces in the start page's… | `src/frontend/features/editor/diff/LazyDiffViewer.ts:7-10` |
| [`NO_NOTES`](diff/useReviewSession.ts.md#interface-NO_NOTES) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/useReviewSession.ts:26` |
| [`ReviewActions`](diff/useReviewSession.ts.md#interface-ReviewActions) | type | ×1 | ×4 |  | `src/frontend/features/editor/diff/useReviewSession.ts:19-24` |
| [`ReviewNote`](diff/review.ts.md#interface-ReviewNote) | interface | ×1 | ×4 |  | `src/frontend/features/editor/diff/review.ts:20-23` |
| [`anchorAt`](diff/review.ts.md#interface-anchorAt) | function | ×1 | ×1 | Anchor at `lines[index]`, quoting neighbours within the same hunk. | `src/frontend/features/editor/diff/review.ts:30-41` |
| [`locateNote`](diff/review.ts.md#interface-locateNote) | function | ×1 | ×1 | Resolve by line text and adjacent same-side context, leaving ambiguous matches outdated. | `src/frontend/features/editor/diff/review.ts:44-78` |

**`BranchDiffFile`** · `src/frontend/features/editor/diff/branchPatch.ts:11-20` · interface · ×6 files · ×14 uses

```ts
export interface BranchDiffFile
```

One file of a branch's diff, shaped like a changed file of a root diff.

**`useReviewSession`** · `src/frontend/features/editor/diff/useReviewSession.ts:29-81` · function · ×4 files · ×4 uses

```ts
export function useReviewSession(root: string, review: ReviewTarget | undefined, files: RootDiffFiles["files"], patches: Record<string, FilePatch>)
```

Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard.

**`formatBranchReview`** · `src/frontend/features/editor/diff/branchPatch.ts:83-91` · function · ×3 files · ×3 uses

```ts
export function formatBranchReview(notes: readonly ReviewNote[]): string
```

The message of a review: a first line, then one block per comment in path and line order: `path:line`, the quoted
line as a fenced snippet, the comment. A comment keeps the line it was written on, also when the diff moved since.

**`parseBranchDiff`** · `src/frontend/features/editor/diff/branchPatch.ts:59-71` · function · ×3 files · ×3 uses

```ts
export function parseBranchDiff({ diff, files }: Pick<FactoryTaskDiff, "diff" | "files">, previous: readonly BranchDiffFile[] = []): BranchDiffFile[]
```

The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the
diff without renames, so one path names one section). A file equal to one in `previous` (path, counts, section) is
that same object, so its rendered lines are not rebuilt.

**`FilePatch`** · `src/frontend/features/editor/diff/useRootDiff.ts:9` · type · ×2 files · ×2 uses

```ts
export type FilePatch
```

**`ReviewTarget`** · `src/frontend/features/editor/diff/useReviewSession.ts:14` · type · ×2 files · ×2 uses

```ts
export type ReviewTarget
```

Review delivery callback and receiver availability, `format` replaces `formatReview` as the sent text.

**`BranchDiff`** · `src/frontend/features/editor/diff/BranchDiff.tsx:51-116` · function · ×1 files · ×1 uses

```tsx
export function BranchDiff({ files, root, review }: { files: BranchDiffFile[] | undefined; root: string; review: BranchDiffReview })
```

A branch's changes as the editor's diff view shows a checkout's: the changed files as a tree, one section per file,
unified or split, laid out like `DiffViewer`. `files` come parsed by `parseBranchDiff` (undefined while the first read runs).

- `root` names the branch in the tree's label
- Selected code offers a comment on its line; comments show under their line, those whose line or file left the diff
  above their file or under the tree

**`Draft`** · `src/frontend/features/editor/diff/useReviewSession.ts:17` · type · ×1 files · ×1 uses

```ts
export type Draft
```

New note when noteId is null, otherwise an existing note.

**`LazyBranchDiff`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:12-15` · constant · ×1 files · ×1 uses

```ts
export const LazyBranchDiff
```

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:7-10` · constant · ×1 files · ×1 uses

```ts
export const LazyDiffViewer
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surfaces in the start page's bundle.

**`NO_NOTES`** · `src/frontend/features/editor/diff/useReviewSession.ts:26` · constant · ×1 files · ×1 uses

```ts
export const NO_NOTES: ReviewNote[]
```

**`ReviewActions`** · `src/frontend/features/editor/diff/useReviewSession.ts:19-24` · type · ×1 files · ×4 uses

```ts
export type ReviewActions
```

**`ReviewNote`** · `src/frontend/features/editor/diff/review.ts:20-23` · interface · ×1 files · ×4 uses

```ts
export interface ReviewNote extends NoteAnchor
```

**`anchorAt`** · `src/frontend/features/editor/diff/review.ts:30-41` · function · ×1 files · ×1 uses

```ts
export function anchorAt(path: string, lines: PatchLine[], index: number, side: ReviewSide): NoteAnchor | null
```

Anchor at `lines[index]`, quoting neighbours within the same hunk.

**`locateNote`** · `src/frontend/features/editor/diff/review.ts:44-78` · function · ×1 files · ×1 uses

```ts
export function locateNote(anchor: NoteAnchor, lines: PatchLine[]): number | null
```

Resolve by line text and adjacent same-side context, leaving ambiguous matches outdated.
