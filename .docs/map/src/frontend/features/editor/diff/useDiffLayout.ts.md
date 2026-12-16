# `src/frontend/features/editor/diff/useDiffLayout.ts`

?

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/factory/TaskDiff.tsx`](../../factory/TaskDiff.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LAYOUTS`](#interface-LAYOUTS) | constant | ×2 | ×2 |  | `src/frontend/features/editor/diff/useDiffLayout.ts:4` |
| [`useDiffLayout`](#interface-useDiffLayout) | function | ×2 | ×2 | Persist layout choice and resolve auto from pane width. | `src/frontend/features/editor/diff/useDiffLayout.ts:15-30` |

<a id="interface-LAYOUTS"></a>

**`LAYOUTS`** · `src/frontend/features/editor/diff/useDiffLayout.ts:4` · constant · ×2 files · ×2 uses

```ts
export const LAYOUTS
```

<a id="interface-useDiffLayout"></a>

**`useDiffLayout`** · `src/frontend/features/editor/diff/useDiffLayout.ts:15-30` · function · ×2 files · ×2 uses

```ts
export function useDiffLayout(container: RefObject<HTMLElement | null>)
```

Persist layout choice and resolve auto from pane width.
