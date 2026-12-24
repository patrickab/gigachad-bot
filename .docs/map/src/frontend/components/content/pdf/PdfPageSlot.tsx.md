# `src/frontend/components/content/pdf/PdfPageSlot.tsx`

One page of the PDF viewer: draws it, bridges redraws with an older picture, and tints it to the app's theme.

The viewer gives every page a box of its final size and mounts the real drawing only near the visible area. While that drawing is missing or being redone, a second canvas shows the last picture or a small one, so a page that has such a picture does not flash blank while scrolling or zooming. Theme color layers lie over the page, with holes so images and links keep their colors.

Consumes:
- The viewer's decisions on which pages are mounted, kept or due for a small picture
- Image and link areas of the page for the color masks

Provides:
- A report each time a page finished drawing or failed to, on which the viewer's document swap depends
- A report when the page's small picture exists or was attempted
- A place for overlays above the page

Invariants:
- The last picture is copied in layout effects, which run before react-pdf's passive effects clear the canvas
- A failed draw must still be reported, or a swap to a rebuilt document would wait forever
- The `data-page-number` attribute is what the page window and the viewer read pages from

State:
- Per page: whether it is drawn, whether the small picture shows, and its image and link areas

Facts:
- Hidden annotations and text notes are removed in place from the array react-pdf then draws: pdf.js draws hidden ones anyway, and the app does not serve the note icons
- A canvas cleared by a GPU reset is drawn again on the browser's `contextrestored` event
- A failed small picture counts as settled, so the scheduler does not retry it
- Color masks apply only once something is drawn, since over a blank canvas they would show as light boxes

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/pdf/pdfCanvas.ts`](pdfCanvas.ts.md)
- [`src/frontend/components/content/pdf/pdfLayout.ts`](pdfLayout.ts.md)
- [`src/frontend/components/content/pdf/pdfPageRegions.ts`](pdfPageRegions.ts.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfPageSlot`](#interface-PdfPageSlot) | constant | ×1 | ×1 | One page's box at its final size, its live canvas exists only while `mounted`. | `src/frontend/components/content/pdf/PdfPageSlot.tsx:28-200` |
| [`dropUnshownAnnotations`](#interface-dropUnshownAnnotations) | function | ×0 | ×0 | Removes, in place, the annotations the annotation layer must not draw: hidden ones, which pdf.js draws anyway, and Text… | `src/frontend/components/content/pdf/PdfPageSlot.tsx:13-19` |

<a id="interface-PdfPageSlot"></a>

**`PdfPageSlot`** · `src/frontend/components/content/pdf/PdfPageSlot.tsx:28-200` · constant · ×1 files · ×1 uses

```tsx
export const PdfPageSlot
```

One page's box at its final size, its live canvas exists only while `mounted`.

- `rasterWidth` is the canvas' render width, CSS-scaled to `width` while a zoom settles
- The backup canvas covers the page whenever the live canvas is blank: the last bitmap while re-rasterizing, a placeholder while unmounted
- `keep` pages hold a low-res placeholder, copied from the canvas on unmount or rendered while `rendersPlaceholder`
- `onPlaceholderChange` reports `settled`: a placeholder exists or its render was attempted

<a id="interface-dropUnshownAnnotations"></a>

**`dropUnshownAnnotations`** · `src/frontend/components/content/pdf/PdfPageSlot.tsx:13-19` · function · ×0 files · ×0 uses

```tsx
export function dropUnshownAnnotations(annotations: { subtype?: string; annotationFlags?: number }[]): void
```

Removes, in place, the annotations the annotation layer must not draw: hidden ones, which pdf.js draws anyway, and Text notes, whose icons the app does not serve.
