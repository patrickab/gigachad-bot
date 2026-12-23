# `src/frontend/features/conversation/ConversationColumn.tsx`

The scrolling column of a conversation's turn cards, shared by the chat and Pi (windowing, follow-the-end, keyboard…

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/ui/TopBarFit.tsx`](../../components/ui/TopBarFit.tsx.md)
- [`src/frontend/components/ui/columnResize.tsx`](../../components/ui/columnResize.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/ConversationTurnCard.tsx`](ConversationTurnCard.tsx.md)
- [`src/frontend/features/conversation/TurnRail.tsx`](TurnRail.tsx.md)
- [`src/frontend/features/conversation/WideModeToggle.tsx`](WideModeToggle.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/turn.css`](../../packages/chat-ui/src/turn.css.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPreview.tsx`](../chat/ChatPreview.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../pi/searchFocus.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConversationColumn`](#interface-ConversationColumn) | function | ×4 | ×4 | The column of a conversation's turns, shared by the chat and Pi: every turn a card, open or collapsed to its header… | `src/frontend/features/conversation/ConversationColumn.tsx:172-493` |
| [`ConversationReveal`](#interface-ConversationReveal) | interface | ×3 | ×3 | A turn to mount, open and scroll to, once per `seq`. | `src/frontend/features/conversation/ConversationColumn.tsx:49-54` |
| [`ConversationTurn`](#interface-ConversationTurn) | interface | ×3 | ×4 | One question and its answer as the column sees it. | `src/frontend/features/conversation/ConversationColumn.tsx:37-46` |
| [`ConversationColumnProps`](#interface-ConversationColumnProps) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/ConversationColumn.tsx:56-86` |
| [`scrollToTurn`](#interface-scrollToTurn) | function | ×1 | ×1 | Scrolls the turn `key` to the top of the view, true when it is mounted. | `src/frontend/features/conversation/ConversationColumn.tsx:114-118` |
| [`TURN_PAGE_SIZE`](#interface-TURN_PAGE_SIZE) | constant | ×0 | ×0 | Turns mounted at first and added per "Show earlier turns": older ones create no elements (smooth streaming). | `src/frontend/features/conversation/ConversationColumn.tsx:22` |

<a id="interface-ConversationColumn"></a>

**`ConversationColumn`** · `src/frontend/features/conversation/ConversationColumn.tsx:172-493` · function · ×4 files · ×4 uses

```tsx
export function ConversationColumn<T extends ConversationTurn>({ turns, renderPreview, previewText, renderBody, renderAfter, renderBefore, header, footer, reveal = null, followSeq = 0, paddingBottom, onColumnChange, scrollRef: outerScrollRef, wide: heldWide, onWideChange, readOnly = false }: ConversationColumnProps<T>)
```

The column of a conversation's turns, shared by the chat and Pi: every turn a card, open or collapsed to its header over a preview.

- The newest turn is open, a live one always; others open and collapse on click, kept by `turn.key`
- Opens at the end and follows it while the reader is there, `paddingBottom` keeps the last turn clear of the floating composer.
  Until the reader first scrolls, clicks or types in it, late layout (diagrams, plots, the composer) keeps it at the end.
  Only a new turn glides into view, a streamed frame or an opened history jumps
- Mounts the newest `TURN_PAGE_SIZE` turns, earlier pages on scrolling up (or "Show earlier turns"); while the reader is away
  from the end the window's top stays put, so appended turns do not push the read ones out
- A collapsed turn renders its preview near the viewport only
- Ctrl/Cmd+Up/Down moves a keyboard focus over the turns, Enter opens or collapses the focused one, Escape drops the focus.
  A key from inside a column's surface (its composer too) reaches that column only, one from elsewhere in the active tab the
  first column that takes it, a text field outside every column keeps its keys. A `readOnly` column takes none
- `reveal` mounts and opens its turn, then scrolls to it (or where its `scroll` says) and holds the view there
- `TurnRail` beside it stands in for the hidden scrollbar
- Column width (drag a card edge, shared app-wide) and wide mode (the top bar's toggle)

<a id="interface-ConversationReveal"></a>

**`ConversationReveal`** · `src/frontend/features/conversation/ConversationColumn.tsx:49-54` · interface · ×3 files · ×3 uses

```tsx
export interface ConversationReveal
```

A turn to mount, open and scroll to, once per `seq`.

<a id="interface-ConversationTurn"></a>

**`ConversationTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:37-46` · interface · ×3 files · ×4 uses

```tsx
export interface ConversationTurn
```

One question and its answer as the column sees it.

<a id="interface-ConversationColumnProps"></a>

**`ConversationColumnProps`** · `src/frontend/features/conversation/ConversationColumn.tsx:56-86` · interface · ×1 files · ×1 uses

```tsx
export interface ConversationColumnProps<T extends ConversationTurn>
```

<a id="interface-scrollToTurn"></a>

**`scrollToTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:114-118` · function · ×1 files · ×1 uses

```tsx
export function scrollToTurn(root: HTMLElement, key: string): boolean
```

Scrolls the turn `key` to the top of the view, true when it is mounted.

<a id="interface-TURN_PAGE_SIZE"></a>

**`TURN_PAGE_SIZE`** · `src/frontend/features/conversation/ConversationColumn.tsx:22` · constant · ×0 files · ×0 uses

```tsx
export const TURN_PAGE_SIZE
```

Turns mounted at first and added per "Show earlier turns": older ones create no elements (smooth streaming).
