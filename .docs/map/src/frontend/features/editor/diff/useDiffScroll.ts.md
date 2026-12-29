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
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`jumpToNote`](#interface-jumpToNote) | function | ×1 | ×1 |  | `src/frontend/features/editor/diff/useDiffScroll.ts:14-19` |
| [`useDiffScroll`](#interface-useDiffScroll) | function | ×1 | ×1 | `blocked` pauses scroll tracking. `jumpToFile` and `registerSection` keep their identity. | `src/frontend/features/editor/diff/useDiffScroll.ts:58-100` |

<a id="interface-jumpToNote"></a>

**`jumpToNote`** · `src/frontend/features/editor/diff/useDiffScroll.ts:14-19` · function · ×1 files · ×1 uses

```ts
export function jumpToNote(container: HTMLElement, direction: 1 | -1)
```

<a id="interface-useDiffScroll"></a>

**`useDiffScroll`** · `src/frontend/features/editor/diff/useDiffScroll.ts:58-100` · function · ×1 files · ×1 uses

```ts
export function useDiffScroll(container: RefObject<HTMLElement | null>, files: RootDiffFiles["files"], blocked: boolean)
```

`blocked` pauses scroll tracking. `jumpToFile` and `registerSection` keep their identity.
