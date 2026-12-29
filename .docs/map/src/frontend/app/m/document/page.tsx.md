# `src/frontend/app/m/document/page.tsx`

The phone page `/m/document` that shows one Markdown or LaTeX document rendered, with its chat.
Entry: Phone document page `/m/document?path=`

Consumes:
- The `path` parameter: a document's path as the phone's workbench list gives it

Provides:
- The rendered document and its chat sheet, or a notice when the link names no document

Facts:
- Reading the address parameters needs the Suspense boundary, because the page is statically exported

## Directory

- [`src/frontend/app/m/document/`](../document.md)

## Imports

- [`src/frontend/features/mobile/MobileScreen.tsx`](../../../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../../../features/mobile/routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../../../features/mobile/ui.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../../../features/mobile/workbench/DocumentScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/m/document/page.tsx:23-29` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/m/document/page.tsx:23-29` · function · ×0 files · ×0 uses

```tsx
export default function MobileDocumentPage()
```
