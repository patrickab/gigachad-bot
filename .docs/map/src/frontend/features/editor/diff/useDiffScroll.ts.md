# `src/frontend/features/editor/diff/useDiffScroll.ts`

Keeps the selected file of a diff in step with scrolling, and jumps to files and review notes

The selected file is the one at the middle of the pane, or the one jumped to until the user scrolls, also by stepping to a search hit. The diff view marks it in its file tree.

Consumes:
- The DOM element each file section registers under its path
- The `data-review-note` markers of the rendered notes
- The event `lib/findInPage.ts` sends to a scroll container before it scrolls it to a search hit

Provides:
- The file at the middle of the pane, the first one at the top of the diff and the last one at its end, updated at most once per animation frame
- A jump to a file selects it at once and glides there (without a glide under reduced motion); it stays selected until the user scrolls
- Jumps to the next or previous note

Invariants:
- Files must be passed in the order their sections are rendered: the search stops at the first section below the middle line or not registered

Facts:
- A scroll event does not tell who scrolled: a wheel event with vertical movement counts by itself, a press or scroll key only once the position has changed, so the code's own scrolling keeps the jumped-to file
- The find bar lies outside the pane, so its reveal event counts as the user's scroll by itself and also stops a running glide
- The left and right arrows are scroll keys, so a note jump by arrow ends the hold on a jumped-to file
- Tracking has to be blocked while the diff is hidden behind the editor
- A note jump leaves 96 pixels above the note for the sticky file header and some code; the header's height and this offset belong together

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/findInPage.ts`](../../../lib/findInPage.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`jumpToNote`](#interface-jumpToNote) | function | ×1 | ×1 |  | `src/frontend/features/editor/diff/useDiffScroll.ts:22-27` |
| [`useDiffScroll`](#interface-useDiffScroll) | function | ×1 | ×1 | `blocked` pauses scroll tracking. `jumpToFile` and `registerSection` keep their identity. | `src/frontend/features/editor/diff/useDiffScroll.ts:109-157` |

<a id="interface-jumpToNote"></a>

**`jumpToNote`** · `src/frontend/features/editor/diff/useDiffScroll.ts:22-27` · function · ×1 files · ×1 uses

```ts
export function jumpToNote(container: HTMLElement, direction: 1 | -1)
```

<a id="interface-useDiffScroll"></a>

**`useDiffScroll`** · `src/frontend/features/editor/diff/useDiffScroll.ts:109-157` · function · ×1 files · ×1 uses

```ts
export function useDiffScroll(container: RefObject<HTMLElement | null>, files: RootDiffFiles["files"], blocked: boolean)
```

`blocked` pauses scroll tracking. `jumpToFile` and `registerSection` keep their identity.
