# `src/frontend/features/editor/diff`

Code review views: show changed files as a diff, take comments on lines and send them as one review.

A person uses these views to check what an agent or they themselves changed, and to hand comments back. There are two: the folder diff shows a git checkout's uncommitted changes live and can open a file in Neovim, and the branch diff shows what a factory task (background agent work) or a thread workspace changed.

For the folder diff, `useRootDiff.ts` reads the changed files when the view becomes visible and whenever the backend reports a change of the checkout, and polls only after a failed read or for a checkout the backend does not watch; it fetches a file's patch again when the backend's fingerprint of the file changed or the last request for it failed. For a branch diff, `useBranchDiff.ts` calls the read its caller supplies, again when the caller's revision changes, and `branchPatch.ts` parses the answer, marking the files the backend left out of the diff as too large to show; `useBranchDiff.ts` also runs the branch's review. Both views hand their files and review to `DiffSurface.tsx`, which draws the whole view and renders each file through `FileSection.tsx`; a text selection becomes a comment anchored to a line. Because the code keeps changing during a review, `review.ts` finds the line again by its text and neighbours, marks a comment as outdated when it cannot, and words the message. `useReviewSession.ts` keeps pending comments in the browser and sends them to the receiver the caller names, or copies them to the clipboard; after a failed send they stay.

## Boundaries

- Both diff views are loaded through `LazyDiffViewer.ts`; only code that is itself loaded on demand, such as the factory's task view, imports one statically, and lint refuses it elsewhere
- Where a branch diff comes from and who receives a review are supplied by the caller; nothing here calls a factory task or an agent thread itself

## Where to change

- Change the layout or toolbar of the diff in both views: `src/frontend/features/editor/diff/DiffSurface.tsx`
- Change the text an agent receives as a review: `src/frontend/features/editor/diff/review.ts`
- Change how a comment finds its line after the code moved: `src/frontend/features/editor/diff/review.ts`
- Change what can be selected for a comment: `src/frontend/features/editor/diff/FileSection.tsx`, `src/frontend/features/editor/diff/diffSelection.ts`
- Change when the folder diff refreshes: `src/frontend/features/editor/diff/useRootDiff.ts`
- Change when a branch diff is read again or how a failed read shows: `src/frontend/features/editor/diff/useBranchDiff.ts`

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`BranchDiff.tsx`](diff/BranchDiff.tsx.md)               | Diff view of a branch (factory task or thread workspace) with line comments, without file editing |
| [`DiffSurface.tsx`](diff/DiffSurface.tsx.md)             | The diff view: the changed files as a tree, in the app's sidebar where there is one, beside one section of diff and… |
| [`DiffViewer.tsx`](diff/DiffViewer.tsx.md)               | Folder diff view of a git checkout: live changes, line notes, sending the review, editing a file in Neovim |
| [`FileSection.tsx`](diff/FileSection.tsx.md)             | Renders one file of a diff, unified or side by side, with its review notes under their lines |
| [`LazyDiffViewer.ts`](diff/LazyDiffViewer.ts.md)         | Loads the code review views (folder diff, branch diff) on demand, in the browser only |
| [`ReviewAnnotations.tsx`](diff/ReviewAnnotations.tsx.md) | Shows review notes and the note editor below a diff line, with edit and delete |
| [`branchPatch.ts`](diff/branchPatch.ts.md)               | Parses a branch's diff from the backend into files for the diff view |
| [`diffSelection.ts`](diff/diffSelection.ts.md)           | Turns the browser's text selection in a diff into the anchor of a review note |
| [`diffTree.tsx`](diff/diffTree.tsx.md)                   | The changed-files tree of the diff views, with git status, line counts, note counts, a path filter and totals |
| [`review.ts`](diff/review.ts.md)                         | Review notes on diff lines: anchoring, finding the line again after changes, storage and review text |
| [`useBranchDiff.ts`](diff/useBranchDiff.ts.md)           | Loads a branch's diff for a view and runs the review comments on it. |
| [`useDiffLayout.ts`](diff/useDiffLayout.ts.md)           | Decides whether a diff is shown unified or side by side, from the user's setting and the pane width |
| [`useDiffNeovim.ts`](diff/useDiffNeovim.ts.md)           | Opens a changed file in Neovim against its committed version, saves it and follows changes on disk |
| [`useDiffScroll.ts`](diff/useDiffScroll.ts.md)           | Keeps the selected file of a diff in step with scrolling, and jumps to files and review notes |
| [`useReviewSession.ts`](diff/useReviewSession.ts.md)     | Runs a diff's review: pending notes, the open draft, and sending the review to a receiver or the clipboard |
| [`useRootDiff.ts`](diff/useRootDiff.ts.md)               | Keeps the changed files and patches of a git checkout up to date for the folder diff, without polling while idle |

## Imports from

- [`src/frontend/components/content/passages/`](../../components/content/passages.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)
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
| [`BranchDiffFile`](diff/branchPatch.ts.md#interface-BranchDiffFile) | interface | ×3 | ×5 |  | `src/frontend/features/editor/diff/branchPatch.ts:6-16` |
| [`useBranchDiff`](diff/useBranchDiff.ts.md#interface-useBranchDiff) | function | ×3 | ×3 | The files of the diff `read` answers, undefined until the first answer. | `src/frontend/features/editor/diff/useBranchDiff.ts:20-54` |
| [`useBranchReview`](diff/useBranchDiff.ts.md#interface-useBranchReview) | function | ×3 | ×3 | The review of `files` as the diff views take it: the comments `storedNotes` holds, sent to `target`. | `src/frontend/features/editor/diff/useBranchDiff.ts:57-62` |
| [`useReviewNotes`](diff/review.ts.md#interface-useReviewNotes) | function | ×3 | ×3 | The pending notes of `root`, kept across reloads. | `src/frontend/features/editor/diff/review.ts:125-136` |
| [`BranchDiff`](diff/BranchDiff.tsx.md#interface-BranchDiff) | function | ×1 | ×1 | `files` is undefined while the first read runs, `root` names the branch. | `src/frontend/features/editor/diff/BranchDiff.tsx:12-18` |
| [`Draft`](diff/useReviewSession.ts.md#interface-Draft) | type | ×1 | ×1 | `noteId` is null for a new note. | `src/frontend/features/editor/diff/useReviewSession.ts:15` |
| [`LazyBranchDiff`](diff/LazyDiffViewer.ts.md#interface-LazyBranchDiff) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:11-14` |
| [`LazyDiffViewer`](diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` |
| [`NO_NOTES`](diff/useReviewSession.ts.md#interface-NO_NOTES) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/useReviewSession.ts:24` |
| [`ReviewActions`](diff/useReviewSession.ts.md#interface-ReviewActions) | type | ×1 | ×4 |  | `src/frontend/features/editor/diff/useReviewSession.ts:17-22` |
| [`ReviewNote`](diff/review.ts.md#interface-ReviewNote) | interface | ×1 | ×4 |  | `src/frontend/features/editor/diff/review.ts:21-24` |
| [`anchorAt`](diff/review.ts.md#interface-anchorAt) | function | ×1 | ×1 |  | `src/frontend/features/editor/diff/review.ts:30-41` |
| [`locateNote`](diff/review.ts.md#interface-locateNote) | function | ×1 | ×1 | The index of the note's line in `lines`, null when it is gone or ambiguous. | `src/frontend/features/editor/diff/review.ts:44-78` |
| [`useReviewSession`](diff/useReviewSession.ts.md#interface-useReviewSession) | function | ×1 | ×1 | `send` clears the notes it sent to `review`; without `review` it copies them and keeps them. | `src/frontend/features/editor/diff/useReviewSession.ts:27-78` |

**`BranchDiffFile`** · `src/frontend/features/editor/diff/branchPatch.ts:6-16` · interface · ×3 files · ×5 uses

```ts
export interface BranchDiffFile
```

**`useBranchDiff`** · `src/frontend/features/editor/diff/useBranchDiff.ts:20-54` · function · ×3 files · ×3 uses

```ts
export function useBranchDiff(read: () => Promise<BranchChanges>, revision: string | number, isEnabled: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The files of the diff `read` answers, undefined until the first answer.

- Reads only while `isEnabled`, and again when `revision` changed; the files read last stay until the new ones arrive
- `read` must keep its identity: a new one means another diff

**`useBranchReview`** · `src/frontend/features/editor/diff/useBranchDiff.ts:57-62` · function · ×3 files · ×3 uses

```ts
export function useBranchReview(storedNotes: StoredReviewNotes, files: BranchDiffFile[] | undefined, target: ReviewTarget)
```

The review of `files` as the diff views take it: the comments `storedNotes` holds, sent to `target`.

**`useReviewNotes`** · `src/frontend/features/editor/diff/review.ts:125-136` · function · ×3 files · ×3 uses

```ts
export function useReviewNotes(root: string): StoredReviewNotes
```

The pending notes of `root`, kept across reloads.

**`BranchDiff`** · `src/frontend/features/editor/diff/BranchDiff.tsx:12-18` · function · ×1 files · ×1 uses

```tsx
export function BranchDiff({ files, root, review, renderAsk, onClose, isShown, start }: {
  files: BranchDiffFile[] | undefined; root: string; review: BranchDiffReview; renderAsk?: (props: AskProps) => ReactNode; onClose?: () => void
  isShown?: boolean
  start?: DiffStartChoice
})
```

`files` is undefined while the first read runs, `root` names the branch.

**`Draft`** · `src/frontend/features/editor/diff/useReviewSession.ts:15` · type · ×1 files · ×1 uses

```ts
export type Draft
```

`noteId` is null for a new note.

**`LazyBranchDiff`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyBranchDiff
```

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyDiffViewer
```

**`NO_NOTES`** · `src/frontend/features/editor/diff/useReviewSession.ts:24` · constant · ×1 files · ×1 uses

```ts
export const NO_NOTES: ReviewNote[]
```

**`ReviewActions`** · `src/frontend/features/editor/diff/useReviewSession.ts:17-22` · type · ×1 files · ×4 uses

```ts
export type ReviewActions
```

**`ReviewNote`** · `src/frontend/features/editor/diff/review.ts:21-24` · interface · ×1 files · ×4 uses

```ts
export interface ReviewNote extends NoteAnchor
```

**`anchorAt`** · `src/frontend/features/editor/diff/review.ts:30-41` · function · ×1 files · ×1 uses

```ts
export function anchorAt(path: string, lines: PatchLine[], index: number, side: ReviewSide): NoteAnchor | null
```

**`locateNote`** · `src/frontend/features/editor/diff/review.ts:44-78` · function · ×1 files · ×1 uses

```ts
export function locateNote(anchor: NoteAnchor, lines: PatchLine[]): number | null
```

The index of the note's line in `lines`, null when it is gone or ambiguous.

**`useReviewSession`** · `src/frontend/features/editor/diff/useReviewSession.ts:27-78` · function · ×1 files · ×1 uses

```ts
export function useReviewSession({ notes, update: updateNotes }: StoredReviewNotes, review: ReviewTarget | undefined, files: RootDiffFiles["files"], patches: Record<string, FilePatch>)
```

`send` clears the notes it sent to `review`; without `review` it copies them and keeps them.
