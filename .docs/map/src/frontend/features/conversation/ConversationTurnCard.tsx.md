# `src/frontend/features/conversation/ConversationTurnCard.tsx`

The one card of a conversation's turn, open or collapsed: the column's turns and the turn rail's scaled-down preview…

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/ui/columnResize.tsx`](../../components/ui/columnResize.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)
- [`src/frontend/packages/chat-ui/src/turn.css`](../../packages/chat-ui/src/turn.css.md)

## Imported by

- [`src/frontend/features/conversation/ConversationColumn.tsx`](ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/TurnRail.tsx`](TurnRail.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConversationTurnCard`](#interface-ConversationTurnCard) | constant | ×2 | ×2 | One turn's card; skipped while its props hold, so a streamed frame re-renders the live turn only. Open or collapsed, it… | `src/frontend/features/conversation/ConversationTurnCard.tsx:76-118` |

<a id="interface-ConversationTurnCard"></a>

**`ConversationTurnCard`** · `src/frontend/features/conversation/ConversationTurnCard.tsx:76-118` · constant · ×2 files · ×2 uses

```tsx
export const ConversationTurnCard
```

One turn's card; skipped while its props hold, so a streamed frame re-renders the live turn only.
Open or collapsed, it is the same card element: a toggled card on screen stays rendered, so the column measures its real size.
