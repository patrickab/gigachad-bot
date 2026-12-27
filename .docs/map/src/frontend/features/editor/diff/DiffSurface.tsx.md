# `src/frontend/features/editor/diff/DiffSurface.tsx`

The diff view itself: the changed files beside per-file diff sections with review comments.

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
- [`src/frontend/components/ui/columnResize.tsx`](../../../components/ui/columnResize.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/diff/diffSelection.ts`](diffSelection.ts.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](diffTree.tsx.md)
- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useDiffLayout.ts`](useDiffLayout.ts.md)
- [`src/frontend/features/editor/diff/useDiffScroll.ts`](useDiffScroll.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/hooks/useSelectionAction.ts`](../../../hooks/useSelectionAction.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/BranchDiff.tsx`](BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiffSurface`](#interface-DiffSurface) | function | ×2 | ×2 | Changed files as a tree and one section per file, unified or split. | `src/frontend/features/editor/diff/DiffSurface.tsx:113-232` |
| [`DiffReview`](#interface-DiffReview) | interface | ×1 | ×1 | The pending review comments, the open draft, what edits them, and the patches they are anchored in. | `src/frontend/features/editor/diff/DiffSurface.tsx:53-59` |
| [`DiffStartChoice`](#interface-DiffStartChoice) | interface | ×1 | ×1 | The choice of what a branch's changes are compared with; the end is always its current state. | `src/frontend/features/editor/diff/DiffSurface.tsx:45-48` |
| [`FOCUS_RING`](#interface-FOCUS_RING) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/DiffSurface.tsx:35` |
| [`DiffEditing`](#interface-DiffEditing) | interface | ×0 | ×0 | Editing files from the diff; while a file opens or is edited, file selection is blocked. | `src/frontend/features/editor/diff/DiffSurface.tsx:90-99` |
| [`DiffSurfaceFile`](#interface-DiffSurfaceFile) | type | ×0 | ×0 |  | `src/frontend/features/editor/diff/DiffSurface.tsx:37` |

<a id="interface-DiffSurface"></a>

**`DiffSurface`** · `src/frontend/features/editor/diff/DiffSurface.tsx:113-232` · function · ×2 files · ×2 uses

```tsx
export function DiffSurface({ files, root, review, unavailable, editing, footer, renderAsk, onClose, isShown = true, start }: {
  files: DiffSurfaceFile[] | undefined
  root: string
  review: DiffReview
  unavailable?: string
  editing?: DiffEditing
  footer?: ReactNode
  /** Answers a question about selected code, absent where nobody does. */
  renderAsk?: (props: AskProps) => ReactNode
  /** Closes the diff when the user shuts the sidebar on its changed files; without it only the files hide. Keep it stable. */
  onClose?: () => void
  /** False while its place in the tab hides it, e.g. behind another panel tab. */
  isShown?: boolean
  /** Absent where there is one start only. */
  start?: DiffStartChoice
})
```

Changed files as a tree and one section per file, unified or split.

- `files` is undefined until a listing was read; `unavailable` says why there is no diff to read
- `root` names the folder or branch in the tree's label
- Selected code offers a question (`renderAsk`) and a comment on its line; comments show under their line, those whose line or file left the diff
  above their file or under the tree

<a id="interface-DiffReview"></a>

**`DiffReview`** · `src/frontend/features/editor/diff/DiffSurface.tsx:53-59` · interface · ×1 files · ×1 uses

```tsx
export interface DiffReview
```

The pending review comments, the open draft, what edits them, and the patches they are anchored in.

<a id="interface-DiffStartChoice"></a>

**`DiffStartChoice`** · `src/frontend/features/editor/diff/DiffSurface.tsx:45-48` · interface · ×1 files · ×1 uses

```tsx
export interface DiffStartChoice
```

The choice of what a branch's changes are compared with; the end is always its current state.

<a id="interface-FOCUS_RING"></a>

**`FOCUS_RING`** · `src/frontend/features/editor/diff/DiffSurface.tsx:35` · constant · ×1 files · ×1 uses

```tsx
export const FOCUS_RING
```

<a id="interface-DiffEditing"></a>

**`DiffEditing`** · `src/frontend/features/editor/diff/DiffSurface.tsx:90-99` · interface · ×0 files · ×0 uses

```tsx
export interface DiffEditing
```

Editing files from the diff; while a file opens or is edited, file selection is blocked.

<a id="interface-DiffSurfaceFile"></a>

**`DiffSurfaceFile`** · `src/frontend/features/editor/diff/DiffSurface.tsx:37` · type · ×0 files · ×0 uses

```tsx
export type DiffSurfaceFile
```
