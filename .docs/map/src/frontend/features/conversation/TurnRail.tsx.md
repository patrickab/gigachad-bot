# `src/frontend/features/conversation/TurnRail.tsx`

Tick marks at a conversation's right edge, one per turn, that preview a turn on hover and jump to it on click.

It stands in for the conversation column's hidden scrollbar. The hover preview is the column's own turn card scaled to 70%, so any change to a turn's look belongs in the card or its content, never here.

Consumes:
- The conversation column's scroller and the turn-key attributes on its mounted cards, from which it reads the turn being read
- The column's own body renderer and set width, so the preview is laid out like the real card before scaling, except in wide mode, where it keeps the set width

Provides:
- Asks the column to jump to a turn; the column does the mounting, opening and scrolling

Invariants:
- It must sit beside the scroller, not in it, as the scroller's clip would cut it off, and its host pane must be positioned
- Editing is paused inside the preview
- Its data attributes are read by the column, which forwards wheel events over the ticks but not over the preview card

State:
- The hovered tick and the key of the turn being read, local to the component

Facts:
- Nothing renders below three turns
- Pointer only, with the ticks hidden from assistive technology: the column's Ctrl/Cmd+Up/Down is the keyboard way over the same turns
- The previewed turn is deferred and memoized, so sweeping over many ticks does not render every card
- The preview's opacity of 0.999 is deliberate: without its own layer Chrome paints a stray strip beside a tall card
- Clicks on controls listed in the card-controls selector, or with text selected, do not jump

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/features/conversation/ConversationTurnCard.tsx`](ConversationTurnCard.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](TurnQuestion.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/ConversationColumn.tsx`](ConversationColumn.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnRail`](#interface-TurnRail) | function | ×1 | ×1 |  | `src/frontend/features/conversation/TurnRail.tsx:52-147` |

<a id="interface-TurnRail"></a>

**`TurnRail`** · `src/frontend/features/conversation/TurnRail.tsx:52-147` · function · ×1 files · ×1 uses

```tsx
export function TurnRail<T extends { key: string; label: string }>({ turns, scroller, bottom = 0, columnWidth, renderBody, onJump, onEnter }: {
  turns: readonly T[]
  scroller: RefObject<HTMLDivElement | null>
  /** Height a floating composer covers. */
  bottom?: number
  /** The column's width, which the card's content is laid out at before scaling. */
  columnWidth: number
  /** An open turn's card content, the column's own. */
  renderBody: (turn: T, index: number, collapse: undefined) => ReactNode
  onJump: (key: string) => void
  /** The pointer came to the rail. */
  onEnter?: () => void
})
```
