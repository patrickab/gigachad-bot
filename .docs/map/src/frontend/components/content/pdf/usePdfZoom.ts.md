# `src/frontend/components/content/pdf/usePdfZoom.ts`

Zoom of the PDF viewer by buttons, keeping the view's center in place, or Ctrl/Cmd + wheel, keeping the cursor's point.

Consumes:
- The viewer's scrolling element

Provides:
- The current zoom, between 100% and 250%, and a delayed one at which pages are redrawn sharply

Invariants:
- The scroll correction runs in a layout effect after the zoom renders, so the point stays put before the browser paints

State:
- The zoom is kept in React state and in a ref, so several wheel events before a render build on each other

Facts:
- Pages stretch their existing picture during zooming and redraw only 150 ms after it rests
- The wheel listener is not passive, because it must stop the browser from zooming the page

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/hooks/useDebouncedValue.ts`](../../../hooks/useDebouncedValue.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](PdfZoomControls.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_ZOOM`](#interface-MAX_ZOOM) | constant | ×1 | ×1 |  | `src/frontend/components/content/pdf/usePdfZoom.ts:10` |
| [`MIN_ZOOM`](#interface-MIN_ZOOM) | constant | ×1 | ×1 |  | `src/frontend/components/content/pdf/usePdfZoom.ts:9` |
| [`PdfZoom`](#interface-PdfZoom) | interface | ×1 | ×1 |  | `src/frontend/components/content/pdf/usePdfZoom.ts:23-31` |
| [`usePdfZoom`](#interface-usePdfZoom) | function | ×1 | ×1 | Zoom of the pages in `scrollRef`, with Ctrl/Cmd + wheel zooming at the cursor. | `src/frontend/components/content/pdf/usePdfZoom.ts:34-82` |

<a id="interface-MAX_ZOOM"></a>

**`MAX_ZOOM`** · `src/frontend/components/content/pdf/usePdfZoom.ts:10` · constant · ×1 files · ×1 uses

```ts
export const MAX_ZOOM
```

<a id="interface-MIN_ZOOM"></a>

**`MIN_ZOOM`** · `src/frontend/components/content/pdf/usePdfZoom.ts:9` · constant · ×1 files · ×1 uses

```ts
export const MIN_ZOOM
```

<a id="interface-PdfZoom"></a>

**`PdfZoom`** · `src/frontend/components/content/pdf/usePdfZoom.ts:23-31` · interface · ×1 files · ×1 uses

```ts
export interface PdfZoom
```

<a id="interface-usePdfZoom"></a>

**`usePdfZoom`** · `src/frontend/components/content/pdf/usePdfZoom.ts:34-82` · function · ×1 files · ×1 uses

```ts
export function usePdfZoom(scrollRef: RefObject<HTMLDivElement | null>): PdfZoom
```

Zoom of the pages in `scrollRef`, with Ctrl/Cmd + wheel zooming at the cursor.
