# `src/frontend/features/chat/ChatPair.tsx`

?

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/chat/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](messages/ChatMessage.tsx.md)
- [`src/frontend/features/chat/messages/MessageAttachments.tsx`](messages/MessageAttachments.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](toolRenderers.tsx.md)
- [`src/frontend/features/chat/tools.ts`](tools.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)
- [`src/frontend/packages/chat-ui/src/turn.css`](../../packages/chat-ui/src/turn.css.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPreview.tsx`](ChatPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatPairBody`](#interface-ChatPairBody) | function | ×2 | ×2 | An open pair's card content: the question, its tool calls and the answer. Props stay equal for a settled pair, so a… | `src/frontend/features/chat/ChatPair.tsx:88-122` |
| [`pairLabel`](#interface-pairLabel) | function | ×2 | ×2 | One-line label for a collapsed question: its first line, else the attachment names. | `src/frontend/features/chat/ChatPair.tsx:16-21` |
| [`chatPairPreview`](#interface-chatPairPreview) | function | ×1 | ×1 | A collapsed pair's preview: the question's images, the tools its answer used and the answer's head; null when it has… | `src/frontend/features/chat/ChatPair.tsx:46-50` |

<a id="interface-ChatPairBody"></a>

**`ChatPairBody`** · `src/frontend/features/chat/ChatPair.tsx:88-122` · function · ×2 files · ×2 uses

```tsx
export function ChatPairBody({ user, assistant, globalIndex, qaIndex, isStreaming, onCollapse, onAttachmentClick, onDelete, onEdit, laterTurnsOf, onBranch }: ChatPairBodyProps)
```

An open pair's card content: the question, its tool calls and the answer. Props stay equal for a settled pair, so a streamed frame skips it.

<a id="interface-pairLabel"></a>

**`pairLabel`** · `src/frontend/features/chat/ChatPair.tsx:16-21` · function · ×2 files · ×2 uses

```tsx
export function pairLabel(user: Message): string
```

One-line label for a collapsed question: its first line, else the attachment names.

<a id="interface-chatPairPreview"></a>

**`chatPairPreview`** · `src/frontend/features/chat/ChatPair.tsx:46-50` · function · ×1 files · ×1 uses

```tsx
export function chatPairPreview(props: ChatPairPreviewProps): ReactNode
```

A collapsed pair's preview: the question's images, the tools its answer used and the answer's head; null when it has none of them.
The column renders it near the viewport only. Props stay equal for a settled pair, so a streamed frame skips it.
