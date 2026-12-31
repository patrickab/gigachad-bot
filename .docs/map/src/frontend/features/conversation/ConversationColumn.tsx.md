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
- Collapsed previews check whether they are in view only after the column has placed its scroll: before that the cards lie elsewhere
- Whether the tab is in front is read at each key press, so a switch of tabs renders no column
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
- [`src/frontend/lib/readerScroll.ts`](../../lib/readerScroll.ts.md)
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
| [`ConversationColumn`](#interface-ConversationColumn) | function | ×3 | ×3 | Every turn as a card, open or collapsed to its header over a preview. | `src/frontend/features/conversation/ConversationColumn.tsx:160-607` |
| [`ConversationTurn`](#interface-ConversationTurn) | interface | ×3 | ×4 | One question and its answer. | `src/frontend/features/conversation/ConversationColumn.tsx:34-43` |
| [`ConversationReveal`](#interface-ConversationReveal) | interface | ×2 | ×2 | A turn to mount, open, scroll to and hold in view, once per `seq`. | `src/frontend/features/conversation/ConversationColumn.tsx:46-51` |
| [`scrollToTurn`](#interface-scrollToTurn) | function | ×2 | ×2 | Scrolls the turn to the top of the view, false when it is not mounted. | `src/frontend/features/conversation/ConversationColumn.tsx:118-122` |
| [`ConversationColumnProps`](#interface-ConversationColumnProps) | interface | ×1 | ×1 |  | `src/frontend/features/conversation/ConversationColumn.tsx:53-84` |
| [`TURN_PAGE_SIZE`](#interface-TURN_PAGE_SIZE) | constant | ×0 | ×0 | Turns mounted at first and added per "Show earlier turns". | `src/frontend/features/conversation/ConversationColumn.tsx:22` |

<a id="interface-ConversationColumn"></a>

**`ConversationColumn`** · `src/frontend/features/conversation/ConversationColumn.tsx:160-607` · function · ×3 files · ×3 uses

```tsx
export function ConversationColumn<T extends ConversationTurn>({ turns, renderPreview, previewText, searchText, renderBody, renderAfter, renderBefore, header, footer, reveal = null, onLoadEarlier, followSeq = 0, paddingBottom, onColumnChange, scrollRef: outerScrollRef, wide: heldWide, onWideChange, readOnly = false }: ConversationColumnProps<T>)
```

Every turn as a card, open or collapsed to its header over a preview.

- The newest turn and a live one are open; a click opens or collapses the others
- Opens at the end and follows it while the reader is there; earlier turns mount on scrolling up
- Ctrl/Cmd+Up/Down moves a focus over the turns, Enter opens or collapses the focused one, Escape drops it

<a id="interface-ConversationTurn"></a>

**`ConversationTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:34-43` · interface · ×3 files · ×4 uses

```tsx
export interface ConversationTurn
```

One question and its answer.

<a id="interface-ConversationReveal"></a>

**`ConversationReveal`** · `src/frontend/features/conversation/ConversationColumn.tsx:46-51` · interface · ×2 files · ×2 uses

```tsx
export interface ConversationReveal
```

A turn to mount, open, scroll to and hold in view, once per `seq`.

<a id="interface-scrollToTurn"></a>

**`scrollToTurn`** · `src/frontend/features/conversation/ConversationColumn.tsx:118-122` · function · ×2 files · ×2 uses

```tsx
export function scrollToTurn(root: HTMLElement, key: string): boolean
```

Scrolls the turn to the top of the view, false when it is not mounted.

<a id="interface-ConversationColumnProps"></a>

**`ConversationColumnProps`** · `src/frontend/features/conversation/ConversationColumn.tsx:53-84` · interface · ×1 files · ×1 uses

```tsx
export interface ConversationColumnProps<T extends ConversationTurn>
```

<a id="interface-TURN_PAGE_SIZE"></a>

**`TURN_PAGE_SIZE`** · `src/frontend/features/conversation/ConversationColumn.tsx:22` · constant · ×0 files · ×0 uses

```tsx
export const TURN_PAGE_SIZE
```

Turns mounted at first and added per "Show earlier turns".
