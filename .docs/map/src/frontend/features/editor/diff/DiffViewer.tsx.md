# `src/frontend/features/editor/diff/DiffViewer.tsx`

Folder diff view of a git checkout: changed files, line notes, sending the review, editing a file in Neovim

Lets a person read a checkout's uncommitted changes live, write notes on lines and hand them over as one review. The review goes to the receiver the caller names, or to the clipboard when there is none, as in the workspace's diff tab, which names none.

Consumes:
- The working-tree changes and patches of `root`, polled while the view is shown
- An optional review target that says whether it can receive now and may offer several receivers
- The Neovim user setting: only when enabled do files that are not deleted get an edit button

Provides:
- Pending notes with their count and the send or copy action, shown only while notes exist
- Left and right arrow keys jump between notes in the diff

Invariants:
- `root` is fixed per mount: callers key the viewer by it

State:
- A revision counter, raised when Neovim closes, restarts the change polling at once

Facts:
- While Neovim is open or opening, file selection and scroll tracking are blocked; once it is open, the diff is hidden rather than unmounted, so its scroll container stays in place
- The active file while editing is cut from the absolute path by the length of `root`, so edited paths must be `<root>/<file>`

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SelectionBubble.tsx`](../../../components/ui/SelectionBubble.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/components/ui/columnResize.tsx`](../../../components/ui/columnResize.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../NeovimEditor.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/diff/diffSelection.ts`](diffSelection.ts.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](diffTree.tsx.md)
- [`src/frontend/features/editor/diff/useDiffLayout.ts`](useDiffLayout.ts.md)
- [`src/frontend/features/editor/diff/useDiffNeovim.ts`](useDiffNeovim.ts.md)
- [`src/frontend/features/editor/diff/useDiffScroll.ts`](useDiffScroll.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/hooks/useSelectionAction.ts`](../../../hooks/useSelectionAction.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/LazyDiffViewer.ts`](LazyDiffViewer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiffViewer`](#interface-DiffViewer) | function | ×0 | ×0 | Show working-tree changes with optional line notes and batched review delivery. `root` is fixed per mount: key the… | `src/frontend/features/editor/diff/DiffViewer.tsx:38-138` |

<a id="interface-DiffViewer"></a>

**`DiffViewer`** · `src/frontend/features/editor/diff/DiffViewer.tsx:38-138` · function · ×0 files · ×0 uses

```tsx
export function DiffViewer({ root, review }: { root: string; review?: ReviewTarget })
```

Show working-tree changes with optional line notes and batched review delivery. `root` is fixed per mount: key the viewer by it.
