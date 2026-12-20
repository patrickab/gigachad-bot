# `src/frontend/features/latex/present`

?

## Parent

- [`src/frontend/features/latex/`](../latex.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`PresentButton.tsx`](present/PresentButton.tsx.md)           | ? |
| [`PresentationWindow.tsx`](present/PresentationWindow.tsx.md) | ? |
| [`PresenterView.tsx`](present/PresenterView.tsx.md)           | ? |
| [`SlideView.tsx`](present/SlideView.tsx.md)                   | ? |
| [`presentParams.ts`](present/presentParams.ts.md)             | ? |
| [`slideEmbeds.ts`](present/slideEmbeds.ts.md)                 | Live frames and videos on presentation slides, placed from the PDF's link annotations. |
| [`slideNotes.ts`](present/slideNotes.ts.md)                   | The fields of a pdf.js annotation that carry a note. |
| [`useAudienceWindow.ts`](present/useAudienceWindow.ts.md)     | ? |
| [`useSlidePosition.ts`](present/useSlidePosition.ts.md)       | ? |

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
