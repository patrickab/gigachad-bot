# `src/frontend/components/content/pdf/usePdfPageWindow.ts`

?

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePdfPageWindow`](#interface-usePdfPageWindow) | function | ×1 | ×1 | Which pages of the scroller hold a canvas or a placeholder, and the one-at-a-time placeholder scheduler. | `src/frontend/components/content/pdf/usePdfPageWindow.ts:35-116` |
| [`PdfPageWindow`](#interface-PdfPageWindow) | interface | ×0 | ×0 |  | `src/frontend/components/content/pdf/usePdfPageWindow.ts:14-27` |

<a id="interface-usePdfPageWindow"></a>

**`usePdfPageWindow`** · `src/frontend/components/content/pdf/usePdfPageWindow.ts:35-116` · function · ×1 files · ×1 uses

```ts
export function usePdfPageWindow(scrollRef: RefObject<HTMLDivElement | null>, ready: boolean, currentPageRef: RefObject<number>): PdfPageWindow
```

Which pages of the scroller hold a canvas or a placeholder, and the one-at-a-time placeholder scheduler.

- `ready`: the pages are laid out, placeholders may render
- `currentPageRef`: the page placeholders render outward from

<a id="interface-PdfPageWindow"></a>

**`PdfPageWindow`** · `src/frontend/components/content/pdf/usePdfPageWindow.ts:14-27` · interface · ×0 files · ×0 uses

```ts
export interface PdfPageWindow
```
