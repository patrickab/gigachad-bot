# `src/frontend/components/ui/SelectionCard.tsx`

Floating card beside selected text, closed by Escape or a press outside.

Consumes:
- The escape layer

Provides:
- A dialog below the selection, or above it when room below is short, quoting the selected text
- Hiding that keeps the content's state

Facts:
- It is rendered into the page body so that key and pointer events inside do not reach listeners on the selected text

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)

## Imported by

- [`src/frontend/components/content/passages/PassageCards.tsx`](../content/passages/PassageCards.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SelectionCard`](#interface-SelectionCard) | function | ×1 | ×4 |  | `src/frontend/components/ui/SelectionCard.tsx:22-58` |

<a id="interface-SelectionCard"></a>

**`SelectionCard`** · `src/frontend/components/ui/SelectionCard.tsx:22-58` · function · ×1 files · ×4 uses

```tsx
export function SelectionCard({ bounds, label, quote, onClose, onPressOutside = onClose, isHidden = false, children }: {
  bounds: DOMRect
  label: string
  /** The selected text, clipped to two lines. */
  quote: string
  onClose: () => void
  /** Called instead of `onClose` for a press outside, also one that starts the next selection. */
  onPressOutside?: () => void
  /** Hides the card but keeps the state of its content. */
  isHidden?: boolean
  children: ReactNode
})
```
