# `src/frontend/features/chat/ChatContainer.tsx`

?

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/chat/ComposerDock.tsx`](ComposerDock.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](composer/ChatInput.tsx.md)
- [`src/frontend/features/chat/composer/CompletionMenu.tsx`](composer/CompletionMenu.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentPreview.tsx`](preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/conversation/useTextHighlights.ts`](../conversation/useTextHighlights.ts.md)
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
| [`ChatReveal`](#interface-ChatReveal) | interface | ×4 | ×4 | Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires… | `src/frontend/features/chat/ChatContainer.tsx:28-33` |
| [`ChatRevealHit`](#interface-ChatRevealHit) | interface | ×4 | ×4 | A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it. | `src/frontend/features/chat/ChatContainer.tsx:18-22` |
| [`ChatContainer`](#interface-ChatContainer) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:124-310` |
| [`ChatContainerProps`](#interface-ChatContainerProps) | interface | ×1 | ×1 |  | `src/frontend/features/chat/ChatContainer.tsx:56-89` |
| [`AttachmentActions`](#interface-AttachmentActions) | interface | ×0 | ×0 | What the chat does with its attachments: composer chips and the previews of message attachments. | `src/frontend/features/chat/ChatContainer.tsx:48-54` |

<a id="interface-ChatReveal"></a>

**`ChatReveal`** · `src/frontend/features/chat/ChatContainer.tsx:28-33` · interface · ×4 files · ×4 uses

```tsx
export interface ChatReveal
```

Asks the chat of `historyFile` to open and scroll to one question, the column's `reveal` by pair; a new `seq` re-fires it for the same index.
With a `hit` it scrolls to the match and paints the query's matches until a reveal without one, or another chat.

<a id="interface-ChatRevealHit"></a>

**`ChatRevealHit`** · `src/frontend/features/chat/ChatContainer.tsx:18-22` · interface · ×4 files · ×4 uses

```tsx
export interface ChatRevealHit
```

A search hit in a pair: the `ordinal`-th match of `query` in its question or answer text, as the chat search counts it.

<a id="interface-ChatContainer"></a>

**`ChatContainer`** · `src/frontend/features/chat/ChatContainer.tsx:124-310` · function · ×1 files · ×1 uses

```tsx
export function ChatContainer({
  chatId,
  draftKey,
  historyFile = null,
  messages,
  historyLoading = false,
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
  composerCommands,
  composerNotice,
  onChatColumnChange,
}: ChatContainerProps)
```

<a id="interface-ChatContainerProps"></a>

**`ChatContainerProps`** · `src/frontend/features/chat/ChatContainer.tsx:56-89` · interface · ×1 files · ×1 uses

```tsx
export interface ChatContainerProps
```

<a id="interface-AttachmentActions"></a>

**`AttachmentActions`** · `src/frontend/features/chat/ChatContainer.tsx:48-54` · interface · ×0 files · ×0 uses

```tsx
export interface AttachmentActions
```

What the chat does with its attachments: composer chips and the previews of message attachments.
