# `src/frontend/features/chat/ChatContainer.tsx`

The chat view: the conversation's question and answer pairs, the floating composer and attachment previews.

Turns a tab's message list into the turns of the shared conversation column and places the composer over it. When the chat was opened from a search hit it scrolls to it, highlights the matches and offers to step through them, and it lets the reader comment on a selected answer passage. Sending, editing and saving are the caller's.

Consumes:
- The chat's messages, streaming state and callbacks from the tab
- Whether the saved history is missing, and why its load failed
- A reveal request naming a chat, a pair and optionally a search match

Provides:
- The complete chat surface of a tab
- A failed history load told over the column, with a retry
- Comments on selected answer passages, kept for the chat's draft key
- The contract for revealing a pair or a search hit in a chat
- A bar above the turns that steps through all of the query's matches in the chat, wrapping around, until cleared
- A send the caller refuses (false) or later rejects gives the message back to the composer

Invariants:
- A reveal is settled once, only for its own chat and after its history loaded
- Settled pairs get equal props on every streamed frame, else the whole conversation re-renders per token
- The search highlight must match like the backend's chat search: the query verbatim, case-insensitive, counted by ordinal
- The matches stepped through are counted in the texts that are highlighted: the question, and the answer without its tags

State:
- Open preview, wide mode, the column element and the revealed turn with its hit in component state; wide mode is held here because the column remounts per chat

Facts:
- Each reveal and each step gets a new sequence number for the column, so that it scrolls once for each
- A search hit in an answer opens its reasoning in the same commit as the reveal, because the hit may lie inside it
- A chat with messages starts loading the markdown renderer
- Every streamed frame pairs the whole message list, keys the pairs and collects all attachments again
- While the history is missing the composer is disabled and refuses a send
- While attachments are prepared the composer blocks the send but its editor stays enabled: a disabled editor loses the focus
- An edit is not possible while a reply streams or attachments are prepared
- A text attachment's preview waits for the fresh file, because Neovim starts from the text it is given

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/components/content/markdown/loadRenderer.ts`](../../components/content/markdown/loadRenderer.ts.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/chat/ToolsMenu.tsx`](ToolsMenu.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/chat/useChatSkills.ts`](useChatSkills.ts.md)
- [`src/frontend/features/conversation/ComposerDock.tsx`](../conversation/ComposerDock.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/conversation/answerPassage.ts`](../conversation/answerPassage.ts.md)
- [`src/frontend/features/conversation/attachments.ts`](../conversation/attachments.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/searchHits.tsx`](../conversation/searchHits.tsx.md)
- [`src/frontend/features/conversation/useConversationRecording.ts`](../conversation/useConversationRecording.ts.md)
- [`src/frontend/features/conversation/useTextHighlights.ts`](../conversation/useTextHighlights.ts.md)
- [`src/frontend/lib/answerSegments.ts`](../../lib/answerSegments.ts.md)
- [`src/frontend/lib/domain/pairs.ts`](../../lib/domain/pairs.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](ChatPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatReveal`](#interface-ChatReveal) | interface | ×4 | ×4 | Asks the chat of `historyFile` to scroll to a pair; a new `seq` asks again. With a `hit` it scrolls to the match,… | `src/frontend/features/chat/ChatContainer.tsx:41-46` |
| [`ChatRevealHit`](#interface-ChatRevealHit) | interface | ×3 | ×3 | The `ordinal`-th match of `query` in a pair's question or answer, as the chat search counts it. | `src/frontend/features/chat/ChatContainer.tsx:30-34` |
| [`ChatContainer`](#interface-ChatContainer) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:155-416` |
| [`ChatContainerProps`](#interface-ChatContainerProps) | interface | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:91-117` |
| [`AttachmentActions`](#interface-AttachmentActions) | interface | ×0 | ×0 |  | `src/frontend/features/chat/ChatContainer.tsx:83-89` |

<a id="interface-ChatReveal"></a>

**`ChatReveal`** · `src/frontend/features/chat/ChatContainer.tsx:41-46` · interface · ×4 files · ×4 uses

```tsx
export interface ChatReveal
```

Asks the chat of `historyFile` to scroll to a pair; a new `seq` asks again.
With a `hit` it scrolls to the match, paints the query's matches and offers to step through them, until cleared,
a reveal without one, or another chat.

<a id="interface-ChatRevealHit"></a>

**`ChatRevealHit`** · `src/frontend/features/chat/ChatContainer.tsx:30-34` · interface · ×3 files · ×3 uses

```tsx
export interface ChatRevealHit
```

The `ordinal`-th match of `query` in a pair's question or answer, as the chat search counts it.

<a id="interface-ChatContainer"></a>

**`ChatContainer`** · `src/frontend/features/chat/ChatContainer.tsx:155-416` · function · ×1 files · ×1 uses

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

**`ChatContainerProps`** · `src/frontend/features/chat/ChatContainer.tsx:91-117` · interface · ×1 files · ×1 uses

```tsx
export interface ChatContainerProps
```

<a id="interface-AttachmentActions"></a>

**`AttachmentActions`** · `src/frontend/features/chat/ChatContainer.tsx:83-89` · interface · ×0 files · ×0 uses

```tsx
export interface AttachmentActions
```
