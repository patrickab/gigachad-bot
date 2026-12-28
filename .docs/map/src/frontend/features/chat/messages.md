# `src/frontend/features/chat/messages`

Draws the messages of a chat: questions, answers with their reasoning, and code results.

The chat view uses these parts for its history. The model's reasoning arrives inside the answer text, wrapped in `<thought>` blocks; `src/frontend/lib/answerSegments.ts` splits the blocks off, and each shows here as a fold at its place in the text, blocks with no text between them as one. A closed fold mounts nothing, so a search hit revealed in an answer opens its reasoning first.

## Boundaries

- The search highlight finds message text by its `data-chat-text` attribute, so that marker must stay on the text element
- Handlers passed to a message must stay the same between renders, or it is redrawn on every streamed frame

## Where to change

- Support another kind of result from code the chat ran, or change which one wins: `src/frontend/features/chat/messages/SandboxOutputElement.tsx`
- Add an action to a message or change how reasoning is shown: `src/frontend/features/chat/messages/ChatMessage.tsx`

## Parent

- [`src/frontend/features/chat/`](../chat.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`ChatMessage.tsx`](messages/ChatMessage.tsx.md)                   | Draws one chat message: a question with its attachments, or an answer with its foldable reasoning. |
| [`SandboxOutputElement.tsx`](messages/SandboxOutputElement.tsx.md) | Shows one result of code the chat's tools ran: an interactive figure, image, text or a download link. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/markdown/`](../../components/content/markdown.md)
- [`src/frontend/features/conversation/`](../conversation.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/features/chat/`](../chat.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssistantMessageContent`](messages/ChatMessage.tsx.md#interface-AssistantMessageContent) | function | ×1 | ×1 |  | `src/frontend/features/chat/messages/ChatMessage.tsx:85-105` |
| [`ChatMessage`](messages/ChatMessage.tsx.md#interface-ChatMessage) | constant | ×1 | ×2 |  | `src/frontend/features/chat/messages/ChatMessage.tsx:158` |
| [`SandboxOutputElement`](messages/SandboxOutputElement.tsx.md#interface-SandboxOutputElement) | constant | ×1 | ×1 |  | `src/frontend/features/chat/messages/SandboxOutputElement.tsx:80` |

**`AssistantMessageContent`** · `src/frontend/features/chat/messages/ChatMessage.tsx:85-105` · function · ×1 files · ×1 uses

```tsx
export function AssistantMessageContent({ content, isStreaming = false, compact, headOnly = false, reasoningRevealSeq }: AssistantMessageContentProps)
```

**`ChatMessage`** · `src/frontend/features/chat/messages/ChatMessage.tsx:158` · constant · ×1 files · ×2 uses

```tsx
export const ChatMessage
```

**`SandboxOutputElement`** · `src/frontend/features/chat/messages/SandboxOutputElement.tsx:80` · constant · ×1 files · ×1 uses

```tsx
export const SandboxOutputElement
```
