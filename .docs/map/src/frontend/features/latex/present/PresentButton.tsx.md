# `src/frontend/features/latex/present/PresentButton.tsx`

?

## Directory

- [`src/frontend/features/latex/present/`](../present.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/latex/present/presentParams.ts`](presentParams.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](../LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PresentButton`](#interface-PresentButton) | function | ×1 | ×1 | Opens the presenter window on a fresh channel, the presenter opens the audience window from there. Turns red when the… | `src/frontend/features/latex/present/PresentButton.tsx:9-20` |

<a id="interface-PresentButton"></a>

**`PresentButton`** · `src/frontend/features/latex/present/PresentButton.tsx:9-20` · function · ×1 files · ×1 uses

```tsx
export function PresentButton({ pdfUrl }: { pdfUrl: string | null })
```

Opens the presenter window on a fresh channel, the presenter opens the audience window from there. Turns red when the browser blocks the popup.
