# `src/frontend/components/content/pdf/pdf.css`

Gives PDF pages the theme's paper and text colours while images and slides keep their own.

Consumes:
- Theme colour variables
- react-pdf's class names

Provides:
- Page card styles, blend layers for light and dark theme, a light-paper mode and true colours for slides

Invariants:
- Imported after react-pdf's stylesheets, whose rules it overrides

Facts:
- The dark theme inverts the page canvas and inverts images back with a backdrop mask
- The page is clipped by `clip-path` because `overflow: hidden` leaves a light rim in rounded corners

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfPages.tsx`](PdfPages.tsx.md)
- [`src/frontend/features/latex/present/SlideView.tsx`](../../../features/latex/present/SlideView.tsx.md)
