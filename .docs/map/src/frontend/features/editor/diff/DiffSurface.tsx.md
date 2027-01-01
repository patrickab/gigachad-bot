# `src/frontend/features/editor/diff/DiffSurface.tsx`

The diff view: a tree of changed files beside each file's diff and its review comments.

It is the frame for reviewing what changed in a folder or branch; the caller supplies the files, their patches and the review actions.

Consumes:
- The file list, patches and review notes from the caller
- The sidebar, which the file tree takes over where there is one
- Performance marks for opening a diff

Provides:
- Selecting text offers to comment on it or, with `renderAsk`, to ask about it
- Left and right arrows jump between comments
- With `editing`, a file opens in the caller's editor in place of the diff
- With `start`, the user picks comparison with the target branch or the session start

Invariants:
- `files` is undefined until a list was read and keeps its identity while unchanged
- `onClose` stays stable
- Anything that goes to a file or comment draws the whole diff first, as it may not be in the page yet

Facts:
- The diff is drawn in stages (`useDrawnRows.ts`), and nothing of the file sections before the layout is known
- While a file opens or is edited, no other file can be selected
- Comments on files that left the diff show under the file tree
- Opening is marked `first` once the layout is known and the first file's patch is read or that file is too large, and `shown` only once everything read is drawn
- A selection is grown to whole words before it becomes a comment or question

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/components/content/passages/PassageActions.tsx`](../../../components/content/passages/PassageActions.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/content/passages/shownText.ts`](../../../components/content/passages/shownText.ts.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/SidebarTakeover.tsx`](../../../components/ui/SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/diff/diffSelection.ts`](diffSelection.ts.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](diffTree.tsx.md)
- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useDiffLayout.ts`](useDiffLayout.ts.md)
- [`src/frontend/features/editor/diff/useDiffScroll.ts`](useDiffScroll.ts.md)
- [`src/frontend/features/editor/diff/useDrawnRows.ts`](useDrawnRows.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/hooks/useSelectionAction.ts`](../../../hooks/useSelectionAction.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/LazyDiffViewer.ts`](LazyDiffViewer.ts.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../factory/TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiffSurface`](#interface-DiffSurface) | function | ×2 | ×2 | - `files` is undefined until a list was read and keeps its identity while unchanged; `unavailable` says why there is no… | `src/frontend/features/editor/diff/DiffSurface.tsx:108-231` |
| [`DiffEditing`](#interface-DiffEditing) | interface | ×0 | ×0 | While a file opens or is edited, no other file can be selected. | `src/frontend/features/editor/diff/DiffSurface.tsx:87-96` |
| [`DiffReview`](#interface-DiffReview) | interface | ×0 | ×0 |  | `src/frontend/features/editor/diff/DiffSurface.tsx:46-52` |
| [`DiffStartChoice`](#interface-DiffStartChoice) | interface | ×0 | ×0 | What a branch's current state is compared with. | `src/frontend/features/editor/diff/DiffSurface.tsx:39-42` |
| [`DiffSurfaceFile`](#interface-DiffSurfaceFile) | type | ×0 | ×0 |  | `src/frontend/features/editor/diff/DiffSurface.tsx:31` |

<a id="interface-DiffSurface"></a>

**`DiffSurface`** · `src/frontend/features/editor/diff/DiffSurface.tsx:108-231` · function · ×2 files · ×2 uses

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

<a id="interface-DiffEditing"></a>

**`DiffEditing`** · `src/frontend/features/editor/diff/DiffSurface.tsx:87-96` · interface · ×0 files · ×0 uses

```tsx
export interface DiffEditing
```

While a file opens or is edited, no other file can be selected.

<a id="interface-DiffReview"></a>

**`DiffReview`** · `src/frontend/features/editor/diff/DiffSurface.tsx:46-52` · interface · ×0 files · ×0 uses

```tsx
export interface DiffReview
```

<a id="interface-DiffStartChoice"></a>

**`DiffStartChoice`** · `src/frontend/features/editor/diff/DiffSurface.tsx:39-42` · interface · ×0 files · ×0 uses

```tsx
export interface DiffStartChoice
```

What a branch's current state is compared with.

<a id="interface-DiffSurfaceFile"></a>

**`DiffSurfaceFile`** · `src/frontend/features/editor/diff/DiffSurface.tsx:31` · type · ×0 files · ×0 uses

```tsx
export type DiffSurfaceFile
```
