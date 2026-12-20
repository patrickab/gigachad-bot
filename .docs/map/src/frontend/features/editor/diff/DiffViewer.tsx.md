# `src/frontend/features/editor/diff/DiffViewer.tsx`

The workspace's folder diff: changed files, inline line notes and the review they form.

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
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/LazyDiffViewer.ts`](LazyDiffViewer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiffViewer`](#interface-DiffViewer) | function | ×0 | ×0 | Show working-tree changes with optional line notes and batched review delivery. `root` is fixed per mount: key the… | `src/frontend/features/editor/diff/DiffViewer.tsx:34-134` |

<a id="interface-DiffViewer"></a>

**`DiffViewer`** · `src/frontend/features/editor/diff/DiffViewer.tsx:34-134` · function · ×0 files · ×0 uses

```tsx
export function DiffViewer({ root, review }: { root: string; review?: ReviewTarget })
```

Show working-tree changes with optional line notes and batched review delivery. `root` is fixed per mount: key the viewer by it.
