# `src/frontend/components/content/pdf/usePdfPageWindow.ts`

Decides which pages of the PDF viewer are drawn in full, which keep a small picture, and which hold nothing.

Pages within two viewport heights of the visible area are drawn in full, and pages much further out keep a low-resolution picture, so scrolling onto a page that has one shows no blank page. The pictures are rendered one at a time while scrolling rests, but without waiting for visible pages to finish drawing.

Consumes:
- Page elements that register themselves and carry their number in `data-page-number`
- Scroll reports and the current page from the viewer

Provides:
- The sets of pages to draw and to keep a picture of
- The single page whose picture should render next, nearest to the current page first

Invariants:
- At most one small picture renders at a time, and only after scrolling rested for 120 ms
- A page that gets drawn or leaves the kept band is dropped as target, which cancels its render

State:
- The page sets live in React state; registered elements and pages whose picture is settled live in refs

Facts:
- A hidden scroller, such as an inactive tab, reports nothing visible; those reports are ignored so its pages stay as they are

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePdfPageWindow`](#interface-usePdfPageWindow) | function | ×1 | ×1 | The page window of `scrollRef`. Placeholders render one at a time once `ready`, outward from the page of… | `src/frontend/components/content/pdf/usePdfPageWindow.ts:31-109` |
| [`PdfPageWindow`](#interface-PdfPageWindow) | interface | ×0 | ×0 |  | `src/frontend/components/content/pdf/usePdfPageWindow.ts:15-28` |

<a id="interface-usePdfPageWindow"></a>

**`usePdfPageWindow`** · `src/frontend/components/content/pdf/usePdfPageWindow.ts:31-109` · function · ×1 files · ×1 uses

```ts
export function usePdfPageWindow(scrollRef: RefObject<HTMLDivElement | null>, ready: boolean, currentPageRef: RefObject<number>): PdfPageWindow
```

The page window of `scrollRef`. Placeholders render one at a time once `ready`, outward from the page of `currentPageRef`.

<a id="interface-PdfPageWindow"></a>

**`PdfPageWindow`** · `src/frontend/components/content/pdf/usePdfPageWindow.ts:15-28` · interface · ×0 files · ×0 uses

```ts
export interface PdfPageWindow
```
