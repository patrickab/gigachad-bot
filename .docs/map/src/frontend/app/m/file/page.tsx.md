# `src/frontend/app/m/file/page.tsx`

The phone page `/m/file` that shows a file attached to a canvas full screen: Markdown, PDF or a diagram.
Entry: Phone file page `/m/file?kind=&path=`

Consumes:
- The `kind` parameter (`document`, `pdf` or `architecture`) and the file's `path`

Provides:
- The view that fits the file's kind, or a notice when the kind or path is invalid

Invariants:
- A new file kind needs an entry in the accepted kinds and its own view here

Facts:
- The back button leads to the canvas list and not to the canvas, because the address carries no canvas key; the browser's own back returns to the canvas
- Reading the address parameters needs the Suspense boundary, because the page is statically exported

## Directory

- [`src/frontend/app/m/file/`](../file.md)

## Imports

- [`src/frontend/features/mobile/MobileScreen.tsx`](../../../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](../../../features/mobile/files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/index.ts`](../../../features/mobile/files/index.ts.md)
- [`src/frontend/features/mobile/routes.ts`](../../../features/mobile/routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../../../features/mobile/ui.tsx.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/m/file/page.tsx:48-54` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/m/file/page.tsx:48-54` · function · ×0 files · ×0 uses

```tsx
export default function MobileFilePage()
```
