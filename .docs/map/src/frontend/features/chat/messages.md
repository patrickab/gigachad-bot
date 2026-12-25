# `src/frontend/features/chat/messages`

Draws the messages of a conversation: questions, answers with their reasoning, attachments and code results.

The chat view uses these parts for its history, and the agent view reuses some of them. The model's reasoning arrives inside the answer text, wrapped in `<thought>` blocks; `src/frontend/lib/answerSegments.ts` splits the blocks off, and each shows here as a fold at its place in the text, blocks with no text between them as one. A closed fold mounts nothing, so a search hit revealed in an answer opens its reasoning first.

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
| [`MessageAttachments.tsx`](messages/MessageAttachments.tsx.md)     | Shows the attachments of a sent message as image tiles and file chips that open a preview. |
| [`SandboxOutputElement.tsx`](messages/SandboxOutputElement.tsx.md) | Shows one result of code the chat's tools ran: an interactive figure, image, text or a download link. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/markdown/`](../../components/content/markdown.md)
- [`src/frontend/features/chat/`](../chat.md)
- [`src/frontend/features/chat/preview/`](preview.md)
- [`src/frontend/features/conversation/`](../conversation.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/features/chat/`](../chat.md)
- [`src/frontend/features/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MessageAttachments`](messages/MessageAttachments.tsx.md#interface-MessageAttachments) | constant | ×2 | ×2 |  | `src/frontend/features/chat/messages/MessageAttachments.tsx:90` |
| [`AssistantMessageContent`](messages/ChatMessage.tsx.md#interface-AssistantMessageContent) | function | ×1 | ×1 | An answer: its text with each reasoning block folded where the model wrote it. | `src/frontend/features/chat/messages/ChatMessage.tsx:95-114` |
| [`ChatMessage`](messages/ChatMessage.tsx.md#interface-ChatMessage) | constant | ×1 | ×2 |  | `src/frontend/features/chat/messages/ChatMessage.tsx:167` |
| [`SandboxOutputElement`](messages/SandboxOutputElement.tsx.md#interface-SandboxOutputElement) | constant | ×1 | ×1 |  | `src/frontend/features/chat/messages/SandboxOutputElement.tsx:83` |

**`MessageAttachments`** · `src/frontend/features/chat/messages/MessageAttachments.tsx:90` · constant · ×2 files · ×2 uses

```tsx
export const MessageAttachments
```

**`AssistantMessageContent`** · `src/frontend/features/chat/messages/ChatMessage.tsx:95-114` · function · ×1 files · ×1 uses

```tsx
export function AssistantMessageContent({ content, isStreaming = false, compact, headOnly = false, reasoningRevealSeq }: AssistantMessageContentProps)
```

An answer: its text with each reasoning block folded where the model wrote it.

**`ChatMessage`** · `src/frontend/features/chat/messages/ChatMessage.tsx:167` · constant · ×1 files · ×2 uses

```tsx
export const ChatMessage
```

**`SandboxOutputElement`** · `src/frontend/features/chat/messages/SandboxOutputElement.tsx:83` · constant · ×1 files · ×1 uses

```tsx
export const SandboxOutputElement
```
