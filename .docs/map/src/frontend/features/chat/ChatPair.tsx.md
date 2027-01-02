# `src/frontend/features/chat/ChatPair.tsx`

Draws one question and answer of a chat, open as a full card or collapsed as a short preview.

Consumes:
- A question and answer message, with the answer's tool calls and failure and the question's attachments

Provides:
- The open pair: question, tool calls, answer
- The collapsed preview: question images, tools used, the answer's head and why the answer failed
- A one-line label for a pair, falling back to attachment names

Invariants:
- Props stay equal for a settled pair, so a streamed frame can skip it

Facts:
- A collapsed answer renders only its head until the reader scrolls or focuses it, which keeps long chats light
- The head is measured in answer text only, so long reasoning before it does not empty the preview
- The answer's message index is its question's index; branching uses the pair's position instead

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/components/content/VisualActions.tsx`](../../components/content/VisualActions.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](messages/ChatMessage.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](toolRenderers.tsx.md)
- [`src/frontend/features/chat/tools.ts`](tools.ts.md)
- [`src/frontend/features/conversation/MessageAttachments.tsx`](../conversation/MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/attachments.ts`](../conversation/attachments.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)
- [`src/frontend/packages/chat-ui/src/turn.css`](../../packages/chat-ui/src/turn.css.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPreview.tsx`](ChatPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatPairBody`](#interface-ChatPairBody) | function | ×2 | ×2 |  | `src/frontend/features/chat/ChatPair.tsx:85-120` |
| [`pairLabel`](#interface-pairLabel) | function | ×2 | ×2 | The question's first line, else its attachment names. | `src/frontend/features/chat/ChatPair.tsx:19-24` |
| [`chatPairPreview`](#interface-chatPairPreview) | function | ×1 | ×1 | A collapsed pair's preview: question images, used tools, answer head and failure; null when it has none of them. | `src/frontend/features/chat/ChatPair.tsx:45-49` |

<a id="interface-ChatPairBody"></a>

**`ChatPairBody`** · `src/frontend/features/chat/ChatPair.tsx:85-120` · function · ×2 files · ×2 uses

```tsx
export function ChatPairBody({ user, assistant, globalIndex, qaIndex, isStreaming, onCollapse, onAttachmentClick, onEdit, laterTurnsOf, onBranch, reasoningRevealSeq }: ChatPairBodyProps)
```

<a id="interface-pairLabel"></a>

**`pairLabel`** · `src/frontend/features/chat/ChatPair.tsx:19-24` · function · ×2 files · ×2 uses

```tsx
export function pairLabel(user: Message): string
```

The question's first line, else its attachment names.

<a id="interface-chatPairPreview"></a>

**`chatPairPreview`** · `src/frontend/features/chat/ChatPair.tsx:45-49` · function · ×1 files · ×1 uses

```tsx
export function chatPairPreview(props: ChatPairPreviewProps): ReactNode
```

A collapsed pair's preview: question images, used tools, answer head and failure; null when it has none of them.
