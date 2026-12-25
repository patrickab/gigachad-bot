# `src/frontend/components/ui/SelectionCard.tsx`

The floating card a `SelectionBubble` opens beside the selected text, shared by the PDF assistant's question and…

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)

## Imported by

- [`src/frontend/components/content/PassageComments.tsx`](../content/PassageComments.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SelectionCard`](#interface-SelectionCard) | function | ×2 | ×4 | A card at the selection's `bounds`, closed by Escape; `onPressOutside` (default: close) takes any press beside it, also… | `src/frontend/components/ui/SelectionCard.tsx:27-59` |

<a id="interface-SelectionCard"></a>

**`SelectionCard`** · `src/frontend/components/ui/SelectionCard.tsx:27-59` · function · ×2 files · ×4 uses

```tsx
export function SelectionCard({ bounds, label, quote, onClose, onPressOutside = onClose, isHidden = false, children }: {
  bounds: DOMRect
  label: string
  /** The selected text, clipped to two lines. */
  quote: string
  onClose: () => void
  onPressOutside?: () => void
  /** Keeps the card and what its content holds, unseen, e.g. while its tab is in the background. */
  isHidden?: boolean
  children: ReactNode
})
```

A card at the selection's `bounds`, closed by Escape; `onPressOutside` (default: close) takes any press beside it, also the one
that starts the next selection. Portaled: native key and pointer events inside must not reach the selection listeners.
