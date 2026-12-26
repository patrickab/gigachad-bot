# `src/frontend/features/chat/ChatContainer.tsx`

The chat view: the conversation's question and answer pairs, the floating composer and attachment previews.

Turns a tab's message list into the turns of the shared conversation column and places the composer over it. It also scrolls to and highlights a search hit when the chat was opened from one, and lets the reader comment on a selected answer passage. Sending, editing and saving are the caller's; this file only reports them.

Consumes:
- The chat's messages, streaming state and callbacks from the tab
- Whether the saved history is missing, and why its load failed
- A reveal request naming a chat, a pair and optionally a search match

Provides:
- The complete chat surface of a tab
- A failed history load told in the column, with a retry
- Comments on selected answer passages, staged as chips on the chat's draft
- The contract for revealing a pair or a search hit in a chat

Invariants:
- A reveal is settled once, only for its own chat and after its history loaded; one for a pair that does not exist settles to nothing
- A hit revealed in an answer opens that answer's reasoning in the same commit, before the column scrolls; other answers stay as they are
- Settled pairs get equal props on every streamed frame, else the whole conversation re-renders per token
- The search highlight must match like the backend's chat search: the query verbatim, case-insensitive, counted by ordinal

State:
- Open preview, wide mode, the column element and the settled reveal in component state; wide mode is held here because the column remounts per chat

Facts:
- While the history is missing the composer is disabled and refuses a send
- While attachments are prepared the composer blocks the send but its editor stays enabled: a disabled editor loses the focus, and every send passes through that state
- The backend counts hits in the raw answer: a query that matches the `<thought>` tags themselves gets ordinals the rendered text does not have
- An edit is not possible while a reply streams or attachments are prepared
- An edit closes the preview of an attachment whose message it removes
- A send the caller refuses with `false` leaves the text in the composer and does not scroll
- A loading history keeps the composer at the bottom, since its empty message list must not show the empty state
- A text attachment's preview waits for the fresh file, because Neovim starts from the text it is given; PDFs and images open at once
- Passages can be commented only when the caller gives a draft key, which holds the comments

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/components/content/markdown/loadRenderer.ts`](../../components/content/markdown/loadRenderer.ts.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/chat/ToolsMenu.tsx`](ToolsMenu.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/conversation/ComposerDock.tsx`](../conversation/ComposerDock.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/conversation/answerPassage.ts`](../conversation/answerPassage.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/useTextHighlights.ts`](../conversation/useTextHighlights.ts.md)
- [`src/frontend/lib/answerSegments.ts`](../../lib/answerSegments.ts.md)
- [`src/frontend/lib/domain/pairs.ts`](../../lib/domain/pairs.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](ChatPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatReveal`](#interface-ChatReveal) | interface | ×4 | ×4 | Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires… | `src/frontend/features/chat/ChatContainer.tsx:39-44` |
| [`ChatRevealHit`](#interface-ChatRevealHit) | interface | ×3 | ×3 | A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it. | `src/frontend/features/chat/ChatContainer.tsx:29-33` |
| [`ChatContainer`](#interface-ChatContainer) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:136-344` |
| [`ChatContainerProps`](#interface-ChatContainerProps) | interface | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:70-101` |
| [`AttachmentActions`](#interface-AttachmentActions) | interface | ×0 | ×0 | What the chat does with its attachments: composer chips and the previews of message attachments. | `src/frontend/features/chat/ChatContainer.tsx:62-68` |

<a id="interface-ChatReveal"></a>

**`ChatReveal`** · `src/frontend/features/chat/ChatContainer.tsx:39-44` · interface · ×4 files · ×4 uses

```tsx
export interface ChatReveal
```

Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires it for the same index.
With a `hit` it scrolls to the match and paints the query's matches until a reveal without one, or another chat.

<a id="interface-ChatRevealHit"></a>

**`ChatRevealHit`** · `src/frontend/features/chat/ChatContainer.tsx:29-33` · interface · ×3 files · ×3 uses

```tsx
export interface ChatRevealHit
```

A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it.

<a id="interface-ChatContainer"></a>

**`ChatContainer`** · `src/frontend/features/chat/ChatContainer.tsx:136-344` · function · ×1 files · ×1 uses

```tsx
export function ChatContainer({
  chatId,
  draftKey,
  historyFile = null,
  messages,
  historyLoading = false,
  loadFailure = null,
  isStreaming,
  onSend,
  onCancel,
  onEditPair,
  onBranch,
  reveal,
  branchMessageIdx,
  slug = null,
  extracting,
  chatInputRef,
  attachmentActions,
  attachMenuItems,
  composerLeading,
  composerNotice,
}: ChatContainerProps)
```

<a id="interface-ChatContainerProps"></a>

**`ChatContainerProps`** · `src/frontend/features/chat/ChatContainer.tsx:70-101` · interface · ×1 files · ×1 uses

```tsx
export interface ChatContainerProps
```

<a id="interface-AttachmentActions"></a>

**`AttachmentActions`** · `src/frontend/features/chat/ChatContainer.tsx:62-68` · interface · ×0 files · ×0 uses

```tsx
export interface AttachmentActions
```

What the chat does with its attachments: composer chips and the previews of message attachments.
