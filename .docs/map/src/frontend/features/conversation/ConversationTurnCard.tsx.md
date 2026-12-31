# `src/frontend/features/conversation/ConversationTurnCard.tsx`

The card of one conversation turn, open or collapsed to a header with a preview.

Both the conversation column and the hover preview of the turn rail (the tick marks at the pane's edge) render this card, so a turn looks the same in both places. A collapsed turn renders its preview only near the viewport, so a long history parses only what is read.

Consumes:
- The turn card and header look from the chat-ui package
- Content rendered by the caller: the preview when collapsed, the turn's regions when open
- From the column, the running of each waiting preview's in-view check once it has placed its scroll

Provides:
- Skips re-rendering while its props hold, so a streamed frame re-renders the live turn only
- A placeholder of 15vh until the preview renders, with the turn's text for screen readers when the caller passes it: the chat does, the agent thread view does not
- Tags each card with its turn key, by which the column and the rail find turns in the DOM

Invariants:
- Every prop needs its comparison in the table at the end of the file, else the type check fails
- The turn key stays unset for a copy outside the column, such as the rail's
- The same card element is kept when a turn toggles, so the column measures its real size

State:
- Whether the preview came near the viewport or was woken by focus; once near, it stays rendered

Facts:
- A preview already in view is not filled by itself on mount: it waits for the column's check, so outside a column, as in the rail's copy, only the intersection observer or a wake fills it
- Content is compared by element type, key and shallow props, so a freshly created element with equal props counts as unchanged
- Only a turn that mounts live eases in, and the open/close animation runs only after a toggle, except for a turn the find bar opens; both are off under reduced motion
- The resize edges sit inside the card because the scroller's clip cuts off everything beside it
- The column and the turn rail render this same card, so a turn's look changes here, in chat-ui's `turn.css` or in the caller's `renderBody`, never in the rail

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/ui/columnResize.tsx`](../../components/ui/columnResize.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)
- [`src/frontend/packages/chat-ui/src/turn.css`](../../packages/chat-ui/src/turn.css.md)

## Imported by

- [`src/frontend/features/conversation/ConversationColumn.tsx`](ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/TurnRail.tsx`](TurnRail.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConversationTurnCard`](#interface-ConversationTurnCard) | constant | ×2 | ×2 | Skipped while its props hold, so a streamed frame re-renders the live turn only | `src/frontend/features/conversation/ConversationTurnCard.tsx:78-133` |
| [`PreviewChecksContext`](#interface-PreviewChecksContext) | constant | ×1 | ×2 | Per waiting preview the check whether it is in view. The column runs them once it has scrolled to where it shows:… | `src/frontend/features/conversation/ConversationTurnCard.tsx:25` |

<a id="interface-ConversationTurnCard"></a>

**`ConversationTurnCard`** · `src/frontend/features/conversation/ConversationTurnCard.tsx:78-133` · constant · ×2 files · ×2 uses

```tsx
export const ConversationTurnCard
```

Skipped while its props hold, so a streamed frame re-renders the live turn only

<a id="interface-PreviewChecksContext"></a>

**`PreviewChecksContext`** · `src/frontend/features/conversation/ConversationTurnCard.tsx:25` · constant · ×1 files · ×2 uses

```tsx
export const PreviewChecksContext
```

Per waiting preview the check whether it is in view. The column runs them once it has scrolled to where it shows: before, the cards lie elsewhere.
