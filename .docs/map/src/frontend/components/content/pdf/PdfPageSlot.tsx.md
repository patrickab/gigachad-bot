# `src/frontend/components/content/pdf/PdfPageSlot.tsx`

?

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
