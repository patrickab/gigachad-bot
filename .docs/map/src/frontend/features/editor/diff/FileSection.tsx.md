# `src/frontend/features/editor/diff/FileSection.tsx`

?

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

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/factory/TaskDiff.tsx`](../../factory/TaskDiff.tsx.md)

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
