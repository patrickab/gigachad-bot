# `src/frontend/features/chat/messages`

?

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
| [`AssistantMessageContent`](messages/ChatMessage.tsx.md#interface-AssistantMessageContent) | function | ×1 | ×1 |  | `src/frontend/features/chat/messages/ChatMessage.tsx:60-89` |
| [`ChatMessage`](messages/ChatMessage.tsx.md#interface-ChatMessage) | constant | ×1 | ×2 |  | `src/frontend/features/chat/messages/ChatMessage.tsx:141` |
| [`SandboxOutputElement`](messages/SandboxOutputElement.tsx.md#interface-SandboxOutputElement) | constant | ×1 | ×1 |  | `src/frontend/features/chat/messages/SandboxOutputElement.tsx:83` |

**`MessageAttachments`** · `src/frontend/features/chat/messages/MessageAttachments.tsx:90` · constant · ×2 files · ×2 uses

```tsx
export const MessageAttachments
```

**`AssistantMessageContent`** · `src/frontend/features/chat/messages/ChatMessage.tsx:60-89` · function · ×1 files · ×1 uses

```tsx
export function AssistantMessageContent({
  content,
  isStreaming,
  compact,
}: AssistantMessageContentProps)
```

**`ChatMessage`** · `src/frontend/features/chat/messages/ChatMessage.tsx:141` · constant · ×1 files · ×2 uses

```tsx
export const ChatMessage
```

**`SandboxOutputElement`** · `src/frontend/features/chat/messages/SandboxOutputElement.tsx:83` · constant · ×1 files · ×1 uses

```tsx
export const SandboxOutputElement
```
