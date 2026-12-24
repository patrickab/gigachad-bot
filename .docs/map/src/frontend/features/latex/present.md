# `src/frontend/features/latex/present`

?

## Parent

- [`src/frontend/features/latex/`](../latex.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`PresentButton.tsx`](present/PresentButton.tsx.md)           | Button that starts presenting a built PDF by opening the presenter window. |
| [`PresentationWindow.tsx`](present/PresentationWindow.tsx.md) | One window of a PDF presentation, either the audience's full-screen slide or the presenter's view, with its keyboard. |
| [`PresenterView.tsx`](present/PresenterView.tsx.md)           | The speaker's screen during a presentation: current and next slide, speaker notes, slide count and elapsed time. |
| [`SlideView.tsx`](present/SlideView.tsx.md)                   | Draws one presentation slide fitted to its box, with live web applets and videos running over it. |
| [`presentParams.ts`](present/presentParams.ts.md)             | Defines the address of a presentation window: which PDF, which role and which sync channel it carries. |
| [`slideEmbeds.ts`](present/slideEmbeds.ts.md)                 | Finds the live web applets and videos a presentation PDF links to, and where on each slide they sit. |
| [`slideNotes.ts`](present/slideNotes.ts.md)                   | Extracts a slide's speaker notes from the PDF page. |
| [`useAudienceWindow.ts`](present/useAudienceWindow.ts.md)     | Opens the audience's window from the presenter's and tracks whether it is open, closed or blocked. |
| [`useSlidePosition.ts`](present/useSlidePosition.ts.md)       | Keeps every window of a presentation on the same slide. |

## Entry points

- [`src/frontend/features/latex/present/PresentationWindow.tsx`](present/PresentationWindow.tsx.md) — Presentation popup windows

## Imports from

- [`src/frontend/components/content/pdf/`](../../components/content/pdf.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)

## Imported by

- [`src/frontend/app/present/`](../../app/present.md)
- [`src/frontend/features/latex/`](../latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PresentButton`](present/PresentButton.tsx.md#interface-PresentButton) | function | ×1 | ×1 | Opens the presenter window on a fresh channel, the presenter opens the audience window from there. Turns red when the… | `src/frontend/features/latex/present/PresentButton.tsx:9-20` |
| [`parsePresentQuery`](present/presentParams.ts.md#interface-parsePresentQuery) | function | ×1 | ×1 | The presentation window a `/present` query string describes, null when it is incomplete. | `src/frontend/features/latex/present/presentParams.ts:23-30` |

**`PresentButton`** · `src/frontend/features/latex/present/PresentButton.tsx:9-20` · function · ×1 files · ×1 uses

```tsx
export function PresentButton({ pdfUrl }: { pdfUrl: string | null })
```

Opens the presenter window on a fresh channel, the presenter opens the audience window from there. Turns red when the browser blocks the popup.

**`parsePresentQuery`** · `src/frontend/features/latex/present/presentParams.ts:23-30` · function · ×1 files · ×1 uses

```ts
export function parsePresentQuery(search: string): PresentParams | null
```

The presentation window a `/present` query string describes, null when it is incomplete.
