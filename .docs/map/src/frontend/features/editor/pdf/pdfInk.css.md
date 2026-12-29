# `src/frontend/features/editor/pdf/pdfInk.css`

Styles the annotation ink drawn over PDF pages.

Consumes:
- The theme's text colour and the light-theme class on the root

Provides:
- The default pen, stored black, shows in the theme's text colour
- On light paper in a dark theme the default pen is black and highlights multiply

Facts:
- `z-index: 1` keeps a stroke that spills into the margin or the next page above that page

## Directory

- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Imported by

- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](AnnotatedPdfViewer.tsx.md)
