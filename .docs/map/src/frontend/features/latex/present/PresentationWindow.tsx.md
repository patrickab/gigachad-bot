# `src/frontend/features/latex/present/PresentationWindow.tsx`

?

## Directory

- [`src/frontend/features/latex/present/`](../present.md)

## Imports

- [`src/frontend/components/content/pdf/pdfLayout.ts`](../../../components/content/pdf/pdfLayout.ts.md)
- [`src/frontend/components/content/pdf/pdfjsWorker.ts`](../../../components/content/pdf/pdfjsWorker.ts.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/latex/present/PresenterView.tsx`](PresenterView.tsx.md)
- [`src/frontend/features/latex/present/SlideView.tsx`](SlideView.tsx.md)
- [`src/frontend/features/latex/present/presentParams.ts`](presentParams.ts.md)
- [`src/frontend/features/latex/present/slideEmbeds.ts`](slideEmbeds.ts.md)
- [`src/frontend/features/latex/present/useAudienceWindow.ts`](useAudienceWindow.ts.md)
- [`src/frontend/features/latex/present/useSlidePosition.ts`](useSlidePosition.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/present/page.tsx`](../../../app/present/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PresentationWindow`](#interface-PresentationWindow) | function | ×0 | ×0 | One presentation window: `audience` shows the slide alone on black, `presenter` adds the next slide, notes and a timer.… | `src/frontend/features/latex/present/PresentationWindow.tsx:29-90` |

<a id="interface-PresentationWindow"></a>

**`PresentationWindow`** · `src/frontend/features/latex/present/PresentationWindow.tsx:29-90` · function · ×0 files · ×0 uses

```tsx
export function PresentationWindow({ pdfUrl, role, channel }: PresentParams)
```

One presentation window: `audience` shows the slide alone on black, `presenter` adds the next slide, notes and a timer. The slide follows every window on `channel`.
