# `src/frontend/features/editor/diff/useDiffScroll.ts`

?

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/factory/TaskDiff.tsx`](../../factory/TaskDiff.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDiffScroll`](#interface-useDiffScroll) | function | ×2 | ×2 | Scroll-tracked file selection over the per-file sections inside `container`; `blocked` pauses tracking. | `src/frontend/features/editor/diff/useDiffScroll.ts:21-56` |
| [`jumpToNote`](#interface-jumpToNote) | function | ×1 | ×1 | Scroll `container` to the next or previous review note below its sticky file header. | `src/frontend/features/editor/diff/useDiffScroll.ts:8-13` |

<a id="interface-useDiffScroll"></a>

**`useDiffScroll`** · `src/frontend/features/editor/diff/useDiffScroll.ts:21-56` · function · ×2 files · ×2 uses

```ts
export function useDiffScroll(container: RefObject<HTMLElement | null>, files: RootDiffFiles["files"], blocked: boolean)
```

Scroll-tracked file selection over the per-file sections inside `container`; `blocked` pauses tracking.

<a id="interface-jumpToNote"></a>

**`jumpToNote`** · `src/frontend/features/editor/diff/useDiffScroll.ts:8-13` · function · ×1 files · ×1 uses

```ts
export function jumpToNote(container: HTMLElement, direction: 1 | -1)
```

Scroll `container` to the next or previous review note below its sticky file header.
