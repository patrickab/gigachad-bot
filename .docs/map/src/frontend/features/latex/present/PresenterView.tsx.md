# `src/frontend/features/latex/present/PresenterView.tsx`

The speaker's screen during a presentation: current and next slide, speaker notes, slide count and elapsed time.

Consumes:
- Speaker notes read from the PDF page's annotations
- Status of the audience window, which decides sound and whether the open button shows

Provides:
- Elapsed time that restarts from zero on each timer reset

Facts:
- Slide videos are muted here while the audience window is open, so only one window plays sound
- The next-slide preview gets no PDF handle on purpose, so it loads no live frames or videos
- The timer resets by remounting through its key

## Directory

- [`src/frontend/features/latex/present/`](../present.md)

## Imports

- [`src/frontend/components/content/pdf/pdfLayout.ts`](../../../components/content/pdf/pdfLayout.ts.md)
- [`src/frontend/features/latex/present/SlideView.tsx`](SlideView.tsx.md)
- [`src/frontend/features/latex/present/slideEmbeds.ts`](slideEmbeds.ts.md)
- [`src/frontend/features/latex/present/slideNotes.ts`](slideNotes.ts.md)
- [`src/frontend/features/latex/present/useAudienceWindow.ts`](useAudienceWindow.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/latex/present/PresentationWindow.tsx`](PresentationWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PresenterView`](#interface-PresenterView) | function | ×1 | ×1 | The presenter's screen: the current slide large, the next one, or a muted "End" after the last slide, small above the… | `src/frontend/features/latex/present/PresenterView.tsx:40-72` |

<a id="interface-PresenterView"></a>

**`PresenterView`** · `src/frontend/features/latex/present/PresenterView.tsx:40-72` · function · ×1 files · ×1 uses

```tsx
export function PresenterView({ pdf, aspects, page, timerResets, audience, videoSrc }: { pdf: PdfDocument; aspects: number[]; page: number; timerResets: number; audience: AudienceWindow; videoSrc?: VideoSource })
```

The presenter's screen: the current slide large, the next one, or a muted "End" after the last slide, small above the current slide's notes, the slide count, the time since the last timer reset and, until it is open, a button for the audience window.
