# `src/frontend/features/chat/messages/ChatMessage.tsx`

Draws one chat message: a question with its attachments, or an answer with its foldable reasoning.

Consumes:
- Message text in which the model's reasoning is wrapped in a `<thought>` block

Provides:
- The message with its actions: edit for questions, branch for answers
- Answer text with the reasoning separated, also for collapsed previews

Invariants:
- Message text sits in an element marked `data-chat-text="<index>:<role>"`, which the search highlight looks up
- Handlers must be stable and bound here by index: a closure per render re-renders the question on every streamed frame

Facts:
- An unclosed `<thought>` tag means the reasoning is still streaming
- Only the first `<thought>` block is split off: an answer that reasoned again after a tool call shows the later block, tags included, as answer text
- The reasoning sits in a native `<details>`, so its markdown is parsed and mounted while the fold is closed, also on every streamed frame
- The waiting dot is suppressed while a tool call runs, which shows its own progress

## Directory

- [`src/frontend/features/chat/messages/`](../messages.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/chat/messages/MessageAttachments.tsx`](MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../../conversation/TurnQuestion.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](../ChatPair.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssistantMessageContent`](#interface-AssistantMessageContent) | function | ×1 | ×1 |  | `src/frontend/features/chat/messages/ChatMessage.tsx:60-89` |
| [`ChatMessage`](#interface-ChatMessage) | constant | ×1 | ×2 |  | `src/frontend/features/chat/messages/ChatMessage.tsx:141` |

<a id="interface-AssistantMessageContent"></a>

**`AssistantMessageContent`** · `src/frontend/features/chat/messages/ChatMessage.tsx:60-89` · function · ×1 files · ×1 uses

```tsx
export function AssistantMessageContent({
  content,
  isStreaming,
  compact,
}: AssistantMessageContentProps)
```

<a id="interface-ChatMessage"></a>

**`ChatMessage`** · `src/frontend/features/chat/messages/ChatMessage.tsx:141` · constant · ×1 files · ×2 uses

```tsx
export const ChatMessage
```
