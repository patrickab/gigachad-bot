# `src/frontend/features/editor/diff/diffSelection.ts`

?

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/factory/TaskDiff.tsx`](../../factory/TaskDiff.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`selectedComment`](#interface-selectedComment) | function | ×2 | ×2 | Capture code only, excluding gutters and comments, within one file and split-view side. | `src/frontend/features/editor/diff/diffSelection.ts:7-42` |
| [`SelectedComment`](#interface-SelectedComment) | type | ×0 | ×0 |  | `src/frontend/features/editor/diff/diffSelection.ts:4` |

<a id="interface-selectedComment"></a>

**`selectedComment`** · `src/frontend/features/editor/diff/diffSelection.ts:7-42` · function · ×2 files · ×2 uses

```ts
export function selectedComment(container: HTMLElement, patches: Record<string, FilePatch>): SelectedComment | null
```

Capture code only, excluding gutters and comments, within one file and split-view side.

<a id="interface-SelectedComment"></a>

**`SelectedComment`** · `src/frontend/features/editor/diff/diffSelection.ts:4` · type · ×0 files · ×0 uses

```ts
export type SelectedComment
```
