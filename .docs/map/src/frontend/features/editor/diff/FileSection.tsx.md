# `src/frontend/features/editor/diff/FileSection.tsx`

Renders one file of a diff, unified or side by side, with its review notes under their lines

The shared building block of the folder diff and the branch diff. It places each note at the line it still matches and lists notes that no longer match above the file's code.

Consumes:
- A parsed patch: missing means loading, `failed` means it could not be read, null lines mean there is nothing to show
- Whether the file was too large to show, which only the branch diff tells; otherwise null lines read as no text diff

Provides:
- Data attributes on every code cell (path, line index, side, column), from which `diffSelection.ts` turns a text selection into a review comment's anchor
- Registration of its DOM element by path, which file jumps and scroll tracking use
- A unified section without notes or draft is skipped by the browser off screen with its height reserved, while all its lines stay in the page

Invariants:
- Props must be primitives or stable references: file and line list are memoized; a new callback renders the file's section again whenever the viewer renders, a new notes or line array or actions object also its large line list
- `data-index` is the index into the patch's `lines` array, not a line number
- The reserved off-screen height is computed from the constants that also style the header, the line list's padding and the line height: a height set by a class instead would not reach it

Facts:
- In side-by-side view a context line shows in both columns but its notes are rendered once
- Line numbers and signs stay outside the cells that carry `data-diff-code`, so that they never enter a selected quote; in the unified view hunk headers and patch notes carry it too
- A new draft whose anchor can no longer be located in the lines is not rendered
- Split sections are never skipped off screen: their lines wrap, and WebKit jumps when a reserved height is wrong (bugs.webkit.org 335846)
- The reserved height has no `auto` keyword on purpose: a remembered drawn height would outlive lines that changed while the section was off screen
- The reserved height leaves out a horizontal scrollbar that takes up space, and jsdom has no layout, so tests do not notice a height that no longer matches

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

- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileSection`](#interface-FileSection) | constant | ×1 | ×1 | One file of the diff, props are primitives or stable references so unchanged files skip re-rendering. | `src/frontend/features/editor/diff/FileSection.tsx:113-145` |
| [`offScreenStyle`](#interface-offScreenStyle) | function | ×0 | ×0 | Let the browser skip style, layout and paint of an off-screen section, reserving its exact height. Only where the… | `src/frontend/features/editor/diff/FileSection.tsx:43-47` |

<a id="interface-FileSection"></a>

**`FileSection`** · `src/frontend/features/editor/diff/FileSection.tsx:113-145` · constant · ×1 files · ×1 uses

```tsx
export const FileSection
```

One file of the diff, props are primitives or stable references so unchanged files skip re-rendering.

<a id="interface-offScreenStyle"></a>

**`offScreenStyle`** · `src/frontend/features/editor/diff/FileSection.tsx:43-47` · function · ×0 files · ×0 uses

```tsx
export function offScreenStyle({ lineCount, split, hasNotes }: { lineCount: number | null; split: boolean; hasNotes: boolean }): CSSProperties | undefined
```

Let the browser skip style, layout and paint of an off-screen section, reserving its exact height.
Only where the height is known. Split lines wrap, and WebKit then jumps when the guess is wrong
(bugs.webkit.org 335846). Review notes are as tall as their text.
No `auto` size: the last drawn height would outlive lines that changed off screen.
