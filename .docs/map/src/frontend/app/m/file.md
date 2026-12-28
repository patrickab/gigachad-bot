# `src/frontend/app/m/file`

The phone page `/m/file`: shows one file full screen, a canvas attachment or a file of a mounted folder.

The address carries the file's path and, for a canvas attachment or a diagram, its kind, which decides the view; an invalid kind or a missing path gets a notice. With a kind, the address also carries the screen the file was opened from, so Back leads to that canvas or files screen, and to the canvas list without a valid one; a file without a kind goes back to its folder.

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
