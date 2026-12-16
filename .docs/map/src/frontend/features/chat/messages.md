# `src/frontend/features/chat/messages`

?

## Parent

- [`src/frontend/features/chat/`](../chat.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`ChatMessage.tsx`](messages/ChatMessage.tsx.md)                   | ? |
| [`MessageAttachments.tsx`](messages/MessageAttachments.tsx.md)     | ? |
| [`SandboxOutputElement.tsx`](messages/SandboxOutputElement.tsx.md) | ? |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/features/chat/`](../chat.md)
- [`src/frontend/features/chat/preview/`](preview.md)
- [`src/frontend/features/conversation/`](../conversation.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/backend/`](../../lib/backend.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/features/chat/`](../chat.md)
- [`src/frontend/features/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MessageAttachments`](messages/MessageAttachments.tsx.md#interface-MessageAttachments) | constant | ×3 | ×3 |  | `src/frontend/features/chat/messages/MessageAttachments.tsx:82` |
| [`AssistantMessageContent`](messages/ChatMessage.tsx.md#interface-AssistantMessageContent) | function | ×1 | ×1 |  | `src/frontend/features/chat/messages/ChatMessage.tsx:62-91` |
| [`ChatMessage`](messages/ChatMessage.tsx.md#interface-ChatMessage) | constant | ×1 | ×2 |  | `src/frontend/features/chat/messages/ChatMessage.tsx:144` |
| [`SandboxOutputElement`](messages/SandboxOutputElement.tsx.md#interface-SandboxOutputElement) | constant | ×1 | ×1 |  | `src/frontend/features/chat/messages/SandboxOutputElement.tsx:80` |

**`MessageAttachments`** · `src/frontend/features/chat/messages/MessageAttachments.tsx:82` · constant · ×3 files · ×3 uses

```tsx
export const MessageAttachments
```

**`AssistantMessageContent`** · `src/frontend/features/chat/messages/ChatMessage.tsx:62-91` · function · ×1 files · ×1 uses

```tsx
export function AssistantMessageContent({
  content,
  isStreaming,
  compact,
}: AssistantMessageContentProps)
```

**`ChatMessage`** · `src/frontend/features/chat/messages/ChatMessage.tsx:144` · constant · ×1 files · ×2 uses

```tsx
export const ChatMessage
```

**`SandboxOutputElement`** · `src/frontend/features/chat/messages/SandboxOutputElement.tsx:80` · constant · ×1 files · ×1 uses

```tsx
export const SandboxOutputElement
```
