# `src/frontend/features/conversation/ConversationColumn.tsx`

The scrolling column that shows a conversation's turns as open or collapsed cards, for the chat and agent threads.

A turn is one question with its answer. The chat and the agent thread view hand their turns and rendering callbacks to this column, so scrolling, paging through history, keyboard movement and column width behave the same in both. It mounts only the newest turns and adds earlier ones on demand, which keeps streaming smooth in long conversations.

Consumes:
- Turn keys that stay the same for the life of a turn, also when an earlier turn goes: open state, focus and jumps are kept by key
- The app-wide column width shared with other resizable columns
- The top bar's fit state, which says whether its controls cover the column
- The active-tab context: the keyboard shortcuts run only in the active tab

Provides:
- Opens at the end and follows it while the reader is within 48 px of it
- The newest turn is open by default and a live turn is always open and cannot be collapsed
- A reveal request mounts, opens and scrolls to a turn once per sequence number, and waits until that turn exists
- Ctrl/Cmd+Up/Down moves a keyboard focus over turns, Enter toggles the focused one, Escape drops the focus
- Wide mode, held by the column itself unless the caller passes the state
- Tells its caller on every scroll event that moves up away from the end, on which a live thread reads its next older page ahead

Invariants:
- One key press reaches one column only: a key from inside a column's surface goes to that column, one from elsewhere to the first column that claims it
- A text field outside every column keeps its keys, and a read-only column takes none
- The scroller's parent element is the column's surface: the composer must sit in it for its keys to count as the column's
- The 12 px card margin constant must match the turn card margin in chat-ui's turn.css, as the clip hugs the card edges

State:
- Open or collapsed turns, page count, window anchor, focused turn and own wide mode live in the component and are lost on remount
- A module-level set of all mounted scrollers and a weak set of claimed key events route keys between columns

Facts:
- While the reader is away from the end the window's first turn is pinned, so appended turns do not unmount the ones being read
- Until the reader first scrolls, clicks or types in the column, or a reveal, a jump to a turn or a move of the keyboard focus comes first, a resize observer keeps it at the end regardless of the pinned flag, because scroll anchoring shifts the view without a reader scroll
- The clip that hides cards behind the top bar also clips hit-testing, so wheel events landing on the parent are forwarded to the scroller
- Jumping to a turn re-reads its position every frame and holds it for 600 ms after landing: previews rendered on the way change heights, which a native smooth scroll would miss
- Earlier turns load by scrolling only when the scroll position is above 0; at 0 on open it would race the first scroll to the end
- Expand and collapse handlers are cached per turn key so that memoized cards keep their props

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/ui/columnResize.tsx`](../../components/ui/columnResize.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../contexts/KeyScope.tsx.md)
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
- [`src/frontend/features/pi/searchFocus.ts`](../pi/searchFocus.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConversationColumn`](#interface-ConversationColumn) | function | ×3 | ×3 | The column of a conversation's turns, shared by the chat and Pi: every turn a card, open or collapsed to its header… | `src/frontend/features/conversation/ConversationColumn.tsx:177-545` |
| [`ConversationReveal`](#interface-ConversationReveal) | interface | ×3 | ×3 | A turn to mount, open and scroll to, once per `seq`. | `src/frontend/features/conversation/ConversationColumn.tsx:50-55` |
| [`ConversationTurn`](#interface-ConversationTurn) | interface | ×3 | ×4 | One question and its answer as the column sees it. | `src/frontend/features/conversation/ConversationColumn.tsx:38-47` |
| [`scrollToTurn`](#interface-scrollToTurn) | function | ×2 | ×2 | Scrolls the turn `key` to the top of the view, true when it is mounted. | `src/frontend/features/conversation/ConversationColumn.tsx:119-123` |
| [`ConversationColumnProps`](#interface-ConversationColumnProps) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/ConversationColumn.tsx:57-91` |
| [`TURN_PAGE_SIZE`](#interface-TURN_PAGE_SIZE) | constant | ×0 | ×0 | Turns mounted at first and added per "Show earlier turns": older ones create no elements (smooth streaming). | `src/frontend/features/conversation/ConversationColumn.tsx:23` |

<a id="interface-ConversationColumn"></a>

**`ConversationColumn`** · `src/frontend/features/conversation/ConversationColumn.tsx:177-545` · function · ×3 files · ×3 uses

```tsx
export function ConversationColumn<T extends ConversationTurn>({ turns, renderPreview, previewText, renderBody, renderAfter, renderBefore, header, footer, reveal = null, onLoadEarlier, onScrollUp, followSeq = 0, paddingBottom, onColumnChange, scrollRef: outerScrollRef, wide: heldWide, onWideChange, readOnly = false }: ConversationColumnProps<T>)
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

**`ConversationReveal`** · `src/frontend/features/conversation/ConversationColumn.tsx:50-55` · interface · ×3 files · ×3 uses

```tsx
export interface ConversationReveal
```

A turn to mount, open and scroll to, once per `seq`.

<a id="interface-ConversationTurn"></a>

**`ConversationTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:38-47` · interface · ×3 files · ×4 uses

```tsx
export interface ConversationTurn
```

One question and its answer as the column sees it.

<a id="interface-scrollToTurn"></a>

**`scrollToTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:119-123` · function · ×2 files · ×2 uses

```tsx
export function scrollToTurn(root: HTMLElement, key: string): boolean
```

Scrolls the turn `key` to the top of the view, true when it is mounted.

<a id="interface-ConversationColumnProps"></a>

**`ConversationColumnProps`** · `src/frontend/features/conversation/ConversationColumn.tsx:57-91` · interface · ×1 files · ×1 uses

```tsx
export interface ConversationColumnProps<T extends ConversationTurn>
```

<a id="interface-TURN_PAGE_SIZE"></a>

**`TURN_PAGE_SIZE`** · `src/frontend/features/conversation/ConversationColumn.tsx:23` · constant · ×0 files · ×0 uses

```tsx
export const TURN_PAGE_SIZE
```

Turns mounted at first and added per "Show earlier turns": older ones create no elements (smooth streaming).
