# `src/frontend/app/m/file`

The phone page `/m/file`: shows a file attached to a canvas full screen, as Markdown, plot, PDF or diagram.

The address carries the file's kind and path, and the kind decides which view opens; an invalid one gets a notice. The page does not know which canvas the file came from, so its back button leads to the canvas list, while the browser's own back returns to the canvas.

## Parent

- [`src/frontend/app/m/`](../m.md)

## Contents

| Name                           | Description |
| ------------------------------ | --- |
| [`page.tsx`](file/page.tsx.md) | The phone page `/m/file` that shows one file full screen: a canvas attachment or a file of a mounted folder |

## Entry points

- [`src/frontend/app/m/file/page.tsx`](file/page.tsx.md) — Phone file page `/m/file?kind=&path=`

## Imports from

- [`src/frontend/features/mobile/`](../../features/mobile.md)
- [`src/frontend/features/mobile/files/`](../../features/mobile/files.md)
- [`src/frontend/lib/`](../../lib.md)
