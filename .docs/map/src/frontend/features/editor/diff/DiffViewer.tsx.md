# `src/frontend/features/editor/diff/DiffViewer.tsx`

Folder diff view of a git checkout: live changes, line notes, handing on the review, editing a file in Neovim.

Lets a person read a checkout's uncommitted changes live, write notes on lines and send them as one review to a reviewer the caller names, such as an agent, or else copy them to the clipboard. `DiffSurface` draws the view; this file adds the live file list, the Neovim editing and the review action.

Consumes:
- The working-tree changes and patches of `root`, kept current while the view is shown
- The stored review notes and the review session that sends or copies them
- The Neovim user setting: only when enabled do files that are not deleted get an edit button

Provides:
- Pending notes with their count and the send or copy action, shown only while notes exist; sent notes are cleared, copied ones kept
- Word to the caller whether a file is open in Neovim, since an unmount drops its unsaved text

Invariants:
- `root` is fixed per mount: callers key the viewer by it
- The view gets no file list until a listing was read, also when the read failed, so pending notes are not reported as gone from the diff
- Where several views show one `root`, each needs its own `id`: notes are kept and the edited file is saved under it

State:
- A revision counter, raised when Neovim closes, has the changes read again at once

Facts:
- The Neovim session mounts with the edited file and ends when it unmounts
- The edited path follows renames and is given to the diff relative to `root`; a file moved out of `root` is given by its absolute path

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
| [`DiffViewer`](#interface-DiffViewer) | function | ×0 | ×0 | The review goes to `reviewer`, without one to the clipboard. `root` must stay the same for one mount: key the viewer by… | `src/frontend/features/editor/diff/DiffViewer.tsx:38-83` |

<a id="interface-DiffViewer"></a>

**`DiffViewer`** · `src/frontend/features/editor/diff/DiffViewer.tsx:38-83` · function · ×0 files · ×0 uses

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
