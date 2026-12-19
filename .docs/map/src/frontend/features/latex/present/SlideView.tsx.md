# `src/frontend/features/latex/present/SlideView.tsx`

?

## Directory

- [`src/frontend/features/latex/present/`](../present.md)

## Imports

- [`src/frontend/components/content/pdf/pdfLayout.ts`](../../../components/content/pdf/pdfLayout.ts.md)
- [`src/frontend/features/latex/present/slideEmbeds.ts`](slideEmbeds.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../../hooks/useElementSize.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/latex/present/PresentationWindow.tsx`](PresentationWindow.tsx.md)
- [`src/frontend/features/latex/present/PresenterView.tsx`](PresenterView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SlideView`](#interface-SlideView) | function | ×2 | ×3 | Page `pageNumber` scaled to fit the box and centered in it, in the PDF's true colours (no dark-theme inversion). The… | `src/frontend/features/latex/present/SlideView.tsx:20-96` |
| [`FALLBACK_ASPECT`](#interface-FALLBACK_ASPECT) | constant | ×1 | ×1 | 4:3, the aspect of a slide whose size is unknown or failed to load. | `src/frontend/features/latex/present/SlideView.tsx:12` |

<a id="interface-SlideView"></a>

**`SlideView`** · `src/frontend/features/latex/present/SlideView.tsx:20-96` · function · ×2 files · ×3 uses

```tsx
export function SlideView({ pageNumber, aspects, pdf, videoSrc, videosMuted = false }: { pageNumber: number; aspects: number[]; pdf?: PdfDocument; videoSrc?: VideoSource; videosMuted?: boolean })
```

Page `pageNumber` scaled to fit the box and centered in it, in the PDF's true colours (no dark-theme inversion). The last drawn page stays up until the next one has rendered, so changing slides never flashes. With `pdf`, every link of the deck whose address carries `embed=1` is loaded up front in a live frame, which covers the link and takes the keyboard while its slide shows. Consecutive pages that link the same address (a slide's overlays) share one frame, which learns from `deck-shown` which of them shows as its `step`. With `videoSrc`, every link of the deck that names a video file plays over its still as its slide shows, without player controls: a click pauses or resumes it, a play badge marks it while it does not play, and the clip ending or the slide being left shows the still again. `videosMuted` plays them without sound, so only one window of a talk speaks.

<a id="interface-FALLBACK_ASPECT"></a>

**`FALLBACK_ASPECT`** · `src/frontend/features/latex/present/SlideView.tsx:12` · constant · ×1 files · ×1 uses

```tsx
export const FALLBACK_ASPECT
```

4:3, the aspect of a slide whose size is unknown or failed to load.
