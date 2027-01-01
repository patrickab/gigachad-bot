# `src/frontend/features/editor/diff/DiffViewer.tsx`

Folder diff view of a git checkout: live changes, line notes, copying the review, editing a file in Neovim.

Lets a person read a checkout's uncommitted changes live, write notes on lines and copy them as one review. `DiffSurface` draws the view; this file adds the live file list, the Neovim editing and the review footer.

Consumes:
- The working-tree changes and patches of `root`, kept current while the view is shown
- The Neovim user setting: only when enabled do files that are not deleted get an edit button

Provides:
- Pending notes with their count and the copy action, shown only while notes exist; the review goes to the clipboard

Invariants:
- `root` is fixed per mount: callers key the viewer by it
- The view gets no file list until a listing was read, also when the read failed, so pending notes are not reported as gone from the diff

State:
- A revision counter, raised when Neovim closes, has the changes read again at once

Facts:
- The edited file's path is cut from the absolute path by the length of `root`, so edited paths must be `<root>/<file>`

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../NeovimEditor.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](useDiffNeovim.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/LazyDiffViewer.ts`](LazyDiffViewer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiffViewer`](#interface-DiffViewer) | function | ×0 | ×0 | The review goes to `reviewer`, without one to the clipboard. `root` must stay the same for one mount: key the viewer by… | `src/frontend/features/editor/diff/DiffViewer.tsx:33-74` |

<a id="interface-DiffViewer"></a>

**`DiffViewer`** · `src/frontend/features/editor/diff/DiffViewer.tsx:33-74` · function · ×0 files · ×0 uses

```tsx
export function DiffViewer({ root, id = root, reviewer, onEditingChange, onClose, isShown = true }: {
  root: string
  id?: string
  reviewer?: ReviewTarget
  onEditingChange?: (isEditing: boolean) => void
  onClose: () => void
  isShown?: boolean
})
```

The review goes to `reviewer`, without one to the clipboard. `root` must stay the same for one mount: key the viewer by it.

- `id` names this diff where several show one `root`: its pending comments are kept and its edited file is saved (`saveOpenDocument`) under it
- `onEditingChange` tells whether a file is open in Neovim, whose unsaved text an unmount drops

`onClose` and `isShown` as in `DiffSurface`.
