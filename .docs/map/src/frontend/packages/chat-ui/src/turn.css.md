# `src/frontend/packages/chat-ui/src/turn.css`

Styles of the chat's question-and-answer cards, collapsed and expanded.

Consumes:
- The host's color and shadow tokens listed in its header
- The `data-turn-arriving` attribute, with which a host marks a turn that arrives live
- The `data-action-count` attribute `Turn.tsx` sets on a region's body, to size the free space on the last line

Provides:
- Variables with which a host can give the cards a glass look
- The card radius and side margin on the page root, so a host can clip the surrounding scroller at the cards' edges

Invariants:
- The free widths on the answer's last line (34, 60, 86px for one to three actions) follow from the action button size and gap set here; a fourth action gets only the first width
- Cards and surfaces clip with `clip`, not `hidden`, or the document outline inside no longer sticks to the pane

Facts:
- The free width is chosen by attribute selectors, not a variable on the body: each change of an inherited variable restyles the whole answer
- Actions move onto the answer's last line only when it ends in a paragraph; the selector depends on the markdown renderer's exact nesting
- Actions show on hover or focus, while one of them is marked failed, and always on touch devices
- The preview's padding equals its edge fade, so the first line is not dimmed while scrolled to the top, nor the last while scrolled to the end

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](../../../features/chat/ChatPair.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../../../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/ConversationTurnCard.tsx`](../../../features/conversation/ConversationTurnCard.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../../features/pi/ThreadTranscript.tsx.md)
