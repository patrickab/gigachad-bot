# `src/frontend/features/editor/diff/useDiffScroll.ts`

Keeps the selected file of a diff in step with scrolling, and jumps to files and review notes

Consumes:
- The DOM element each file section registers under its path
- The `data-review-note` markers of the rendered notes

Provides:
- The file at the top of the viewport, updated at most once per animation frame
- Jumps to a file, and to the next or previous note

Invariants:
- Files must be passed in the order their sections are rendered: the search stops at the first section below the top edge or not registered

Facts:
- Tracking has to be blocked while the diff is hidden behind the editor
- A note jump leaves 96 pixels above the note for the sticky file header and some code; the header's height and this offset belong together

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/BranchDiff.tsx`](BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDiffScroll`](#interface-useDiffScroll) | function | ×2 | ×2 | Scroll-tracked file selection over the per-file sections inside `container`; `blocked` pauses tracking. | `src/frontend/features/editor/diff/useDiffScroll.ts:24-59` |
| [`jumpToNote`](#interface-jumpToNote) | function | ×1 | ×1 | Scroll `container` to the next or previous review note below its sticky file header. | `src/frontend/features/editor/diff/useDiffScroll.ts:11-16` |

<a id="interface-useDiffScroll"></a>

**`useDiffScroll`** · `src/frontend/features/editor/diff/useDiffScroll.ts:24-59` · function · ×2 files · ×2 uses

```ts
export function useDiffScroll(container: RefObject<HTMLElement | null>, files: RootDiffFiles["files"], blocked: boolean)
```

Scroll-tracked file selection over the per-file sections inside `container`; `blocked` pauses tracking.

<a id="interface-jumpToNote"></a>

**`jumpToNote`** · `src/frontend/features/editor/diff/useDiffScroll.ts:11-16` · function · ×1 files · ×1 uses

```ts
export function jumpToNote(container: HTMLElement, direction: 1 | -1)
```

Scroll `container` to the next or previous review note below its sticky file header.
