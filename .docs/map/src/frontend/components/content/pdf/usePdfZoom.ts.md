# `src/frontend/components/content/pdf/usePdfZoom.ts`

The PDF viewer's zoom by buttons, Ctrl/Cmd + wheel, pinch and two fingers, keeping the zoomed spot in place.

While the zoom changes, the already drawn pages are only stretched, and they are laid out anew once it rests, so a long document zooms smoothly. The viewer takes from here both the zoom to lay out at and the factor to stretch by.

Consumes:
- The viewer's scrolling element and the box that holds all pages at their stretched size
- The pages' aspect ratios and their width at zoom 1
- The shared wheel and two-finger gesture hooks

Provides:
- The current zoom, the settled zoom the pages are laid out at, and the stretch between the two
- A range from 100% to 250%, higher on a narrow viewer up to the full page width
- Zooming around a given point, by default the viewport's center; steps of 25%

Invariants:
- The scroll correction runs in a layout effect after the zoom renders, so the point stays put before the browser paints
- The scroller and the pages box share an offset parent, as the pages' origin is the difference of their offsets

State:
- The zoom is kept in React state and in a ref, so several events before a render build on each other
- The pinned spot and the shown zoom and stretch live in refs

Facts:
- A wheel without Ctrl/Cmd is left to the scroller's native scrolling
- The zoom settles 150 ms after it rests
- On the new layout only the vertical position is corrected, from the scroller's current position, as the gaps between pages do not scale
- Screen points are divided by the screen scale, which is not 1 where a drawing canvas scales the viewer

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/pdf/pdfLayout.ts`](pdfLayout.ts.md)
- [`src/frontend/hooks/useDebouncedValue.ts`](../../../hooks/useDebouncedValue.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/hooks/useWheelGestures.ts`](../../../hooks/useWheelGestures.ts.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](PdfZoomControls.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MIN_ZOOM`](#interface-MIN_ZOOM) | constant | ×1 | ×1 |  | `src/frontend/components/content/pdf/usePdfZoom.ts:11` |
| [`PdfZoom`](#interface-PdfZoom) | interface | ×1 | ×1 |  | `src/frontend/components/content/pdf/usePdfZoom.ts:18-28` |
| [`usePdfZoom`](#interface-usePdfZoom) | function | ×1 | ×1 | Zoom of the pages in `pagesRef`, which scroll in `scrollRef` and are `renderWidth` px wide at zoom 1. | `src/frontend/components/content/pdf/usePdfZoom.ts:34-109` |

<a id="interface-MIN_ZOOM"></a>

**`MIN_ZOOM`** · `src/frontend/components/content/pdf/usePdfZoom.ts:11` · constant · ×1 files · ×1 uses

```ts
export const MIN_ZOOM
```

<a id="interface-PdfZoom"></a>

**`PdfZoom`** · `src/frontend/components/content/pdf/usePdfZoom.ts:18-28` · interface · ×1 files · ×1 uses

```ts
export interface PdfZoom
```

<a id="interface-usePdfZoom"></a>

**`usePdfZoom`** · `src/frontend/components/content/pdf/usePdfZoom.ts:34-109` · function · ×1 files · ×1 uses

```ts
export function usePdfZoom({ scrollRef, pagesRef, pageAspects, renderWidth }: {
  scrollRef: RefObject<HTMLDivElement | null>
  /** The box of all pages at their stretched size. */
  pagesRef: RefObject<HTMLDivElement | null>
  pageAspects: number[] | null
  renderWidth: number
}): PdfZoom
```

Zoom of the pages in `pagesRef`, which scroll in `scrollRef` and are `renderWidth` px wide at zoom 1.
