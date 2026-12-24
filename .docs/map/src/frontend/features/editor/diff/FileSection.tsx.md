# `src/frontend/features/editor/diff/FileSection.tsx`

Renders one file of a diff, unified or side by side, with its review notes under their lines

The shared building block of the folder diff and the branch diff. It places each note at the line it still matches and lists notes that no longer match above the file's code.

Consumes:
- A parsed patch: missing means loading, `failed` means it could not be read, null lines mean there is no text diff

Provides:
- Data attributes on every code cell (path, line index, side, column) from which a text selection is turned into a note anchor
- Registration of its DOM element by path, which file jumps and scroll tracking use

Invariants:
- Props must be primitives or stable references: file and line list are memoized, and an inline callback or a new array re-renders the large line lists on every poll and scroll
- `data-index` is the index into the patch's `lines` array, not a line number

Facts:
- In side-by-side view a context line shows in both columns but its notes are rendered once
- Only code cells carry `data-diff-code`; line numbers and signs stay outside so that they never enter a selected quote
- A new draft whose anchor can no longer be located in the lines is not rendered

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/components/ui/columnResize.tsx`](../../../components/ui/columnResize.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](diffTree.tsx.md)
- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/lib/diff.ts`](../../../lib/diff.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/BranchDiff.tsx`](BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileSection`](#interface-FileSection) | constant | ×2 | ×2 | One file of the diff, props are primitives or stable references so unchanged files skip re-rendering. | `src/frontend/features/editor/diff/FileSection.tsx:89-119` |

<a id="interface-FileSection"></a>

**`FileSection`** · `src/frontend/features/editor/diff/FileSection.tsx:89-119` · constant · ×2 files · ×2 uses

```tsx
export const FileSection
```

One file of the diff, props are primitives or stable references so unchanged files skip re-rendering.
