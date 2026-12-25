# `src/frontend/features/latex/present/PresentationWindow.tsx`

One window of a PDF presentation, either the audience's full-screen slide or the presenter's view, with its keyboard.
Entry: Presentation popup windows

The content of the popup windows a talk runs in. It loads the PDF, follows the slide position shared by every window of the talk, and turns keys into slide changes, full screen, timer resets and opening the audience window.

Consumes:
- Window parameters naming the PDF, the role and the sync channel
- Messages from embedded slide applets that hand back keys they did not use

Provides:
- The same keys work while an embedded applet holds the keyboard, as far as the applet hands them back

Invariants:
- Full screen is requested only from a key or click handler or for a key an applet handed back, because browsers demand a user gesture

State:
- The loaded PDF with its page aspects, and the count of timer resets, in component state

Facts:
- The audience's surround is black in both themes, written as `bg-[#000]`: globals.css removes Tailwind's default palette, so `bg-black` compiles to nothing
- Enter only enters full screen and never changes the slide
- Opening the audience window by key exists only in the presenter window
- Keys are handled while the PDF still loads, when any slide change clamps to slide 1 and is sent to the other windows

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
| [`PresentationWindow`](#interface-PresentationWindow) | function | ×0 | ×0 | One presentation window: `audience` shows the slide alone on black, `presenter` adds the next slide, notes and a timer.… | `src/frontend/features/latex/present/PresentationWindow.tsx:31-95` |

<a id="interface-PresentationWindow"></a>

**`PresentationWindow`** · `src/frontend/features/latex/present/PresentationWindow.tsx:31-95` · function · ×0 files · ×0 uses

```tsx
export function PresentationWindow({ pdfUrl, role, channel }: PresentParams)
```

One presentation window: `audience` shows the slide alone on black, `presenter` adds the next slide, notes and a timer. The slide follows every window on `channel`.
