# `src/frontend/features/editor/diff/diffSelection.ts`

Turns the browser's text selection in a diff into the anchor of a review note

Lets a person comment on exactly the code they marked. It leaves out line numbers, signs and review notes in between; in the unified view a hunk header or patch note inside the selection is taken along.

Consumes:
- The data attributes the diff's file sections put on each code cell
- The parsed lines of the selected file

Provides:
- An anchor on the last selected line, with the selected code attached, and the screen bounds for the comment button
- Null when nothing usable is selected: blank text, or a selection across files or across the two columns of the side-by-side view

Invariants:
- Both ends of the selection must lie in code cells of the same file and column
- The passed patches must be those rendered: the cell's index is looked up in their lines

Facts:
- Empty code lines inside the selection are kept as blank lines of the selected text

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SelectedComment`](#interface-SelectedComment) | type | ×1 | ×4 |  | `src/frontend/features/editor/diff/diffSelection.ts:5` |
| [`selectedComment`](#interface-selectedComment) | function | ×1 | ×2 | The selected code, without gutters and comments; null unless it lies within one file and split-view side. | `src/frontend/features/editor/diff/diffSelection.ts:8-47` |

<a id="interface-SelectedComment"></a>

**`SelectedComment`** · `src/frontend/features/editor/diff/diffSelection.ts:5` · type · ×1 files · ×4 uses

```ts
export type SelectedComment
```

<a id="interface-selectedComment"></a>

**`selectedComment`** · `src/frontend/features/editor/diff/diffSelection.ts:8-47` · function · ×1 files · ×2 uses

```ts
export function selectedComment(container: HTMLElement, patches: Record<string, FilePatch>): SelectedComment | null
```

The selected code, without gutters and comments; null unless it lies within one file and split-view side.
