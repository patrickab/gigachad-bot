# `src/frontend/features/conversation/ConversationColumn.tsx`

The scrolling column that shows a conversation's turns as open or collapsed cards, for the chat and agent threads.

A turn is one question with its answer. The chat and the agent thread view hand their turns and rendering callbacks to this column, so scrolling, paging through history, keyboard movement and column width behave the same in both. It mounts only the newest turns and adds earlier ones on demand.

Consumes:
- Turn keys that stay the same for the life of a turn
- The app-wide column width, the top bar's fit state and the active-tab context
- The turn card's side margin and corner radius as CSS variables of chat-ui's turn.css, which the clip reads

Provides:
- Opens at the end and follows it while the reader is near it
- The newest turn is open by default, a live one always; a new turn leaves the one before it open for a reader away from the end
- A reveal request mounts, opens and scrolls to a turn once per sequence number
- Ctrl/Cmd+Up/Down moves a keyboard focus over turns, Enter toggles it, Escape drops it
- Older turns the caller still has to load are asked for as soon as the reader leaves the end, and from the turn rail
- The find bar can have it open a turn that is collapsed or not mounted; unless the reader takes it over, the turn closes again after

Invariants:
- One key press reaches one column only
- The scroller's parent element is the column's surface: the composer must sit in it

State:
- Open turns, window anchor, focused turn and own wide mode live in the component and are lost on remount

Facts:
- At most the newest 20 turns mount at first
- Until the reader first interacts (wheel, touch, pointer or key on the scroller), a resize observer keeps it at the end
- A scroll made for the reader where the pointer cannot reach the column, through `lib/readerScroll`, counts as such an interaction
- The cards are clipped only while the top bar's controls cover the column, by `roundedPageClip`, which the workbench's PDF pane uses too
- Jumping to a turn re-reads its position every frame and holds it after landing
- The clip also clips hit-testing, so wheel events on the parent are forwarded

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
- [`src/frontend/lib/findInPage.ts`](../../lib/findInPage.ts.md)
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
| [`ConversationColumn`](#interface-ConversationColumn) | function | ×3 | ×3 | The column of a conversation's turns, shared by the chat and Pi: every turn a card, open or collapsed to its header… | `src/frontend/features/conversation/ConversationColumn.tsx:188-635` |
| [`ConversationReveal`](#interface-ConversationReveal) | interface | ×3 | ×3 | A turn to mount, open and scroll to, once per `seq`. | `src/frontend/features/conversation/ConversationColumn.tsx:52-57` |
| [`ConversationTurn`](#interface-ConversationTurn) | interface | ×3 | ×4 | One question and its answer as the column sees it. | `src/frontend/features/conversation/ConversationColumn.tsx:40-49` |
| [`scrollToTurn`](#interface-scrollToTurn) | function | ×2 | ×2 | Scrolls the turn `key` to the top of the view, true when it is mounted. | `src/frontend/features/conversation/ConversationColumn.tsx:128-132` |
| [`ConversationColumnProps`](#interface-ConversationColumnProps) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/ConversationColumn.tsx:59-93` |
| [`TURN_PAGE_SIZE`](#interface-TURN_PAGE_SIZE) | constant | ×0 | ×0 | Turns mounted at first and added per "Show earlier turns": older ones create no elements (smooth streaming). | `src/frontend/features/conversation/ConversationColumn.tsx:25` |

<a id="interface-ConversationColumn"></a>

**`ConversationColumn`** · `src/frontend/features/conversation/ConversationColumn.tsx:188-635` · function · ×3 files · ×3 uses

```tsx
export function ConversationColumn<T extends ConversationTurn>({ turns, renderPreview, previewText, searchText, renderBody, renderAfter, renderBefore, header, footer, reveal = null, onLoadEarlier, followSeq = 0, paddingBottom, onColumnChange, scrollRef: outerScrollRef, wide: heldWide, onWideChange, readOnly = false }: ConversationColumnProps<T>)
```

The column of a conversation's turns, shared by the chat and Pi: every turn a card, open or collapsed to its header over a preview.

- The newest turn is open, a live one always, and stays open when a new one arrives while the reader is away from the end; others open and collapse on click, kept by `turn.key`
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
- The find bar searches collapsed and unmounted turns by their `searchText` and opens one while it shows a hit there. A turn the
  reader clicks into meanwhile, or that is in view when the bar closes, stays open
- `TurnRail` beside it stands in for the hidden scrollbar
- Column width (drag a card edge, shared app-wide) and wide mode (the top bar's toggle)

<a id="interface-ConversationReveal"></a>

**`ConversationReveal`** · `src/frontend/features/conversation/ConversationColumn.tsx:52-57` · interface · ×3 files · ×3 uses

```tsx
export interface ConversationReveal
```

A turn to mount, open and scroll to, once per `seq`.

<a id="interface-ConversationTurn"></a>

**`ConversationTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:40-49` · interface · ×3 files · ×4 uses

```tsx
export interface ConversationTurn
```

One question and its answer as the column sees it.

<a id="interface-scrollToTurn"></a>

**`scrollToTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:128-132` · function · ×2 files · ×2 uses

```tsx
export function scrollToTurn(root: HTMLElement, key: string): boolean
```

Scrolls the turn `key` to the top of the view, true when it is mounted.

<a id="interface-ConversationColumnProps"></a>

**`ConversationColumnProps`** · `src/frontend/features/conversation/ConversationColumn.tsx:59-93` · interface · ×1 files · ×1 uses

```tsx
export interface ConversationColumnProps<T extends ConversationTurn>
```

<a id="interface-TURN_PAGE_SIZE"></a>

**`TURN_PAGE_SIZE`** · `src/frontend/features/conversation/ConversationColumn.tsx:25` · constant · ×0 files · ×0 uses

```tsx
export const TURN_PAGE_SIZE
```

Turns mounted at first and added per "Show earlier turns": older ones create no elements (smooth streaming).
