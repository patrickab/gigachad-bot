# `src/frontend/features/editor/diff`

Code review views: show changed files as a diff, take comments on lines and send or copy them as one review.

A person uses these views to check what an agent or they themselves changed, and to hand comments back. There are two kinds of diff: the folder diff shows a git checkout's uncommitted changes live and can open a file in Neovim, and a branch diff shows what a factory task (background agent work) or a thread workspace changed.

For the folder diff, `useRootDiff.ts` reads the changed files when the view becomes visible and again when the backend reports a change of the checkout or the window gets the focus, and polls only after a failed read or for a checkout the backend does not watch; it fetches a file's patch again when the backend's fingerprint of the file changed or the last request for it failed. A file edited in Neovim (`useDiffNeovim.ts`) keeps its session through a rename and takes up changes made on disk. For a branch diff, `useBranchDiff.ts` calls the read its caller supplies, again when the caller's revision changes or, in the live form, when the checkout it watches changes; `branchPatch.ts` parses the answer, marking the files the backend left out of the diff as too large to show, and `useBranchDiff.ts` also runs the branch's review. The folder diff's view (`DiffViewer.tsx`) and the desktop's branch diffs hand their files and review to `DiffSurface.tsx`, which draws the whole view and renders each file through `FileSection.tsx`; a text selection becomes a comment anchored to a line. So that a large diff opens quickly, no line is drawn before `useDiffLayout.ts` knows the layout, and `useDrawnRows.ts` then draws what a pane shows first and the rest once the pane keeps its width, or all at once before a jump to a file or comment. While the user scrolls, `useDiffScroll.ts` takes the file at the middle of the pane as the current one; a file jumped to stays current until the user scrolls, also by stepping to a search hit. The list of files in `diffTree.tsx` glides to the current file, unless a filter is entered there. Because the code keeps changing during a review, `review.ts` keeps pending comments in the browser, finds their line again by its text and neighbours, marks a comment as outdated when it cannot, and words the message. `useReviewSession.ts` sends the comments to the receiver its caller names, such as the agent thread, or without one copies them to the clipboard; after a failed send they stay.

## Boundaries

- The folder diff and the desktop thread's branch diff are loaded through `LazyDiffViewer.ts`; only code that is itself loaded on demand, such as the factory's task view, imports a view statically, and lint refuses it elsewhere
- Where a branch diff comes from and who receives a review are supplied by the caller; nothing here calls a factory task or an agent thread itself

## Where to change

- Change the layout or toolbar of the diff in both views: `src/frontend/features/editor/diff/DiffSurface.tsx`
- Change the text an agent receives as a review, or how a comment finds its line after the code moved: `src/frontend/features/editor/diff/review.ts`
- Change what can be selected for a comment: `src/frontend/features/editor/diff/FileSection.tsx`, `src/frontend/features/editor/diff/diffSelection.ts`
- Change how much of a large diff is drawn at first and when the rest follows: `src/frontend/features/editor/diff/useDrawnRows.ts`
- Change when the folder diff refreshes: `src/frontend/features/editor/diff/useRootDiff.ts`
- Change when a branch diff is read again or how a failed read shows: `src/frontend/features/editor/diff/useBranchDiff.ts`

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`DiffSurface.tsx`](diff/DiffSurface.tsx.md)             | The diff view: a tree of changed files beside each file's diff and its review comments. |
| [`DiffViewer.tsx`](diff/DiffViewer.tsx.md)               | Folder diff view of a git checkout: live changes, line notes, handing on the review, editing a file in Neovim. |
| [`FileSection.tsx`](diff/FileSection.tsx.md)             | Renders one file of a diff, unified or side by side, with its review notes under their lines. |
| [`LazyDiffViewer.ts`](diff/LazyDiffViewer.ts.md)         | Loads the code review views (folder diff, branch diff) on demand, in the browser only. |
| [`ReviewAnnotations.tsx`](diff/ReviewAnnotations.tsx.md) | The review comments of a diff: saved notes, the field to write one, and the button that hands the review over. |
| [`branchPatch.ts`](diff/branchPatch.ts.md)               | Parses a branch's diff from the backend into files for the diff view |
| [`diffSelection.ts`](diff/diffSelection.ts.md)           | Turns the browser's text selection in a diff into the anchor of a review note |
| [`diffTree.tsx`](diff/diffTree.tsx.md)                   | The changed-files tree of the diff views, with git status, counts, a path filter and totals, following the current file |
| [`review.ts`](diff/review.ts.md)                         | Review notes on diff lines: anchoring, finding the line again after changes, storage and review text |
| [`useBranchDiff.ts`](diff/useBranchDiff.ts.md)           | Loads a branch's diff for a view, can keep it live, and runs the review comments on it. |
| [`useDiffLayout.ts`](diff/useDiffLayout.ts.md)           | Decides whether a diff is shown unified or side by side, from the user's setting and the pane width. |
| [`useDiffNeovim.ts`](diff/useDiffNeovim.ts.md)           | Opens a changed file in Neovim against its committed version, saves it and follows renames and changes on disk. |
| [`useDiffScroll.ts`](diff/useDiffScroll.ts.md)           | Keeps the selected file of a diff in step with scrolling, and jumps to files and review notes |
| [`useDrawnRows.ts`](diff/useDrawnRows.ts.md)             | How much of a diff is drawn: first what a pane shows, then by itself the rest, or all at once on request. |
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
- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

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
| [`useBranchReview`](diff/useBranchDiff.ts.md#interface-useBranchReview) | function | ×3 | ×3 | The review of `files` as the diff views take it: the comments `storedNotes` holds, sent to `target`. | `src/frontend/features/editor/diff/useBranchDiff.ts:102-107` |
| [`useReviewNotes`](diff/review.ts.md#interface-useReviewNotes) | function | ×3 | ×3 | The pending notes of `root`, kept across reloads. | `src/frontend/features/editor/diff/review.ts:119-130` |
| [`LazyDiffViewer`](diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×2 | ×2 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` |
| [`useBranchDiff`](diff/useBranchDiff.ts.md#interface-useBranchDiff) | function | ×2 | ×2 | The files of the diff `read` answers, undefined until the first answer. | `src/frontend/features/editor/diff/useBranchDiff.ts:27-68` |
| [`DiffSurface`](diff/DiffSurface.tsx.md#interface-DiffSurface) | function | ×1 | ×1 | - `files` is undefined until a list was read and keeps its identity while unchanged; `unavailable` says why there is no… | `src/frontend/features/editor/diff/DiffSurface.tsx:108-231` |
| [`Draft`](diff/useReviewSession.ts.md#interface-Draft) | type | ×1 | ×1 | `noteId` is null for a new note. | `src/frontend/features/editor/diff/useReviewSession.ts:12` |
| [`LazyBranchDiff`](diff/LazyDiffViewer.ts.md#interface-LazyBranchDiff) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:11-14` |
| [`NO_NOTES`](diff/useReviewSession.ts.md#interface-NO_NOTES) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/useReviewSession.ts:21` |
| [`ReviewActions`](diff/useReviewSession.ts.md#interface-ReviewActions) | type | ×1 | ×4 |  | `src/frontend/features/editor/diff/useReviewSession.ts:14-19` |
| [`ReviewButton`](diff/ReviewAnnotations.tsx.md#interface-ReviewButton) | function | ×1 | ×1 | Hands the comments of a diff over, from its top row. | `src/frontend/features/editor/diff/ReviewAnnotations.tsx:10-19` |
| [`ReviewNote`](diff/review.ts.md#interface-ReviewNote) | interface | ×1 | ×4 |  | `src/frontend/features/editor/diff/review.ts:22-25` |
| [`anchorAt`](diff/review.ts.md#interface-anchorAt) | function | ×1 | ×1 |  | `src/frontend/features/editor/diff/review.ts:31-42` |
| [`locateNote`](diff/review.ts.md#interface-locateNote) | function | ×1 | ×1 | The index of the note's line in `lines`, null when it is gone or ambiguous. | `src/frontend/features/editor/diff/review.ts:45-79` |
| [`useLiveBranchDiff`](diff/useBranchDiff.ts.md#interface-useLiveBranchDiff) | function | ×1 | ×1 | The diff `read` answers, live while it shows in the app tab in front: read again whenever a file, a commit or a branch… | `src/frontend/features/editor/diff/useBranchDiff.ts:71-99` |
| [`useReviewSession`](diff/useReviewSession.ts.md#interface-useReviewSession) | function | ×1 | ×1 | `send` clears the notes it sent to `review`; without `review` it copies them and keeps them. | `src/frontend/features/editor/diff/useReviewSession.ts:24-75` |

**`BranchDiffFile`** · `src/frontend/features/editor/diff/branchPatch.ts:6-16` · interface · ×3 files · ×5 uses

```ts
export interface BranchDiffFile
```

**`useBranchReview`** · `src/frontend/features/editor/diff/useBranchDiff.ts:102-107` · function · ×3 files · ×3 uses

```ts
export function useBranchReview(storedNotes: StoredReviewNotes, files: BranchDiffFile[] | undefined, target: ReviewTarget)
```

The review of `files` as the diff views take it: the comments `storedNotes` holds, sent to `target`.

**`useReviewNotes`** · `src/frontend/features/editor/diff/review.ts:119-130` · function · ×3 files · ×3 uses

```ts
export function useReviewNotes(root: string): StoredReviewNotes
```

The pending notes of `root`, kept across reloads.

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` · constant · ×2 files · ×2 uses

```ts
export const LazyDiffViewer
```

**`useBranchDiff`** · `src/frontend/features/editor/diff/useBranchDiff.ts:27-68` · function · ×2 files · ×2 uses

```ts
export function useBranchDiff(read: () => Promise<BranchChanges>, revision: string | number, isEnabled: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The files of the diff `read` answers, undefined until the first answer.

- Reads only while `isEnabled`, and again when `revision` changed; the files read last stay until the new ones arrive
- `read` must keep its identity: a new one means another diff

**`DiffSurface`** · `src/frontend/features/editor/diff/DiffSurface.tsx:108-231` · function · ×1 files · ×1 uses

```tsx
export function DiffSurface({ files, root, review, unavailable, editing, renderAsk, onClose, isShown = true, start, heading, headerAction }: {
  files: DiffSurfaceFile[] | undefined
  root: string
  review: DiffReview
  unavailable?: string
  editing?: DiffEditing
  renderAsk?: (props: AskProps) => ReactNode
  /** Closes the diff: the button in its top row, or the user shuts the sidebar on its files. Without it, or while a file is edited, shutting the sidebar only hides the files. Keep it stable. */
  onClose?: () => void
  /** False while e.g. another panel tab hides it or its panel shuts: the sidebar is then given back. */
  isShown?: boolean
  start?: DiffStartChoice
  /** What the diff compares, at the left of its top row. */
  heading?: string
  headerAction?: ReactNode
})
```

- `files` is undefined until a list was read and keeps its identity while unchanged; `unavailable` says why there is no diff
- `root` names the folder or branch
- Comments whose line or file left the diff show above their file or under the tree
- Left and right arrows jump between comments

**`Draft`** · `src/frontend/features/editor/diff/useReviewSession.ts:12` · type · ×1 files · ×1 uses

```ts
export type Draft
```

`noteId` is null for a new note.

**`LazyBranchDiff`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyBranchDiff
```

**`NO_NOTES`** · `src/frontend/features/editor/diff/useReviewSession.ts:21` · constant · ×1 files · ×1 uses

```ts
export const NO_NOTES: ReviewNote[]
```

**`ReviewActions`** · `src/frontend/features/editor/diff/useReviewSession.ts:14-19` · type · ×1 files · ×4 uses

```ts
export type ReviewActions
```

**`ReviewButton`** · `src/frontend/features/editor/diff/ReviewAnnotations.tsx:10-19` · function · ×1 files · ×1 uses

```tsx
export function ReviewButton({ label, count, isBusy, onClick }: { label: string; count: number; isBusy: boolean; onClick: () => void })
```

Hands the comments of a diff over, from its top row.

**`ReviewNote`** · `src/frontend/features/editor/diff/review.ts:22-25` · interface · ×1 files · ×4 uses

```ts
export interface ReviewNote extends NoteAnchor
```

**`anchorAt`** · `src/frontend/features/editor/diff/review.ts:31-42` · function · ×1 files · ×1 uses

```ts
export function anchorAt(path: string, lines: PatchLine[], index: number, side: ReviewSide): NoteAnchor | null
```

**`locateNote`** · `src/frontend/features/editor/diff/review.ts:45-79` · function · ×1 files · ×1 uses

```ts
export function locateNote(anchor: NoteAnchor, lines: PatchLine[]): number | null
```

The index of the note's line in `lines`, null when it is gone or ambiguous.

**`useLiveBranchDiff`** · `src/frontend/features/editor/diff/useBranchDiff.ts:71-99` · function · ×1 files · ×1 uses

```ts
export function useLiveBranchDiff(read: () => Promise<BranchChanges>, checkout: string | null, isShown: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The diff `read` answers, live while it shows in the app tab in front: read again whenever a file, a commit or a branch of `checkout` changes.

**`useReviewSession`** · `src/frontend/features/editor/diff/useReviewSession.ts:24-75` · function · ×1 files · ×1 uses

```ts
export function useReviewSession({ notes, update: updateNotes }: StoredReviewNotes, review: ReviewTarget | undefined, files: RootDiffFiles["files"], patches: Record<string, FilePatch>)
```

`send` clears the notes it sent to `review`; without `review` it copies them and keeps them.
