# `src/frontend/features/chat/messages/ChatMessage.tsx`

Draws one chat message: a question with its attachments, or an answer with its foldable reasoning.

Consumes:
- An answer split into reasoning and text segments, in the order the model wrote them

Provides:
- The message with its actions: edit for questions, branch for answers
- An answer with one fold per reasoning segment at its place in the text, also for collapsed previews
- A reveal counter that opens all reasoning of an answer in the commit it changes in, for search hits

Invariants:
- Message text sits in an element marked `data-chat-text="<index>:<role>"`, which the search highlight looks up
- Handlers must be stable and bound here by index: a closure per render re-renders the question on every streamed frame
- Only the last segment of a streaming answer renders as streaming, and only unfinished reasoning pulses

Facts:
- A closed fold mounts no reasoning, so the browser's own page search does not find text in it
- The fold's header is a button because the search highlight skips button text: any other element would count its label as a hit and shift the ordinals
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
