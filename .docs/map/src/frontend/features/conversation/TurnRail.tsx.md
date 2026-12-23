# `src/frontend/features/conversation/TurnRail.tsx`

The turns of a conversation as ticks at the pane's right edge, in place of a scrollbar: hovering shows a turn's own…

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/features/conversation/ConversationTurnCard.tsx`](ConversationTurnCard.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](TurnQuestion.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/ConversationColumn.tsx`](ConversationColumn.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnRail`](#interface-TurnRail) | function | ×1 | ×1 |  | `src/frontend/features/conversation/TurnRail.tsx:51-143` |

<a id="interface-TurnRail"></a>

**`TurnRail`** · `src/frontend/features/conversation/TurnRail.tsx:51-143` · function · ×1 files · ×1 uses

```tsx
export function TurnRail<T extends { key: string; label: string }>({ turns, scroller, bottom = 0, columnWidth, renderBody, onJump }: {
  turns: readonly T[]
  scroller: RefObject<HTMLDivElement | null>
  /** Height a floating composer covers. */
  bottom?: number
  /** The column's width, which the card's content is laid out at before scaling. */
  columnWidth: number
  /** An open turn's card content, the column's own. */
  renderBody: (turn: T, index: number, collapse: undefined) => ReactNode
  onJump: (key: string) => void
})
```
