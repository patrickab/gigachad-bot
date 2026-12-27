# `src/frontend/features/conversation/useConversationRecording.ts`

What the performance records learn from a conversation in front (`@/lib/perf`): its surface, whether an answer streams,…

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../chat/ChatContainer.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useConversationRecording`](#interface-useConversationRecording) | function | ×2 | ×2 | Report the conversation while the enclosing tab is in front, and the steps of the send `watch` waits for. | `src/frontend/features/conversation/useConversationRecording.ts:72-89` |
| [`useSendWatch`](#interface-useSendWatch) | function | ×2 | ×2 |  | `src/frontend/features/conversation/useConversationRecording.ts:67-69` |
| [`SendWatch`](#interface-SendWatch) | interface | ×1 | ×1 | A view's wait for the message it sent and for its answer, on behalf of the running `send`. | `src/frontend/features/conversation/useConversationRecording.ts:35-42` |
| [`ConversationRecording`](#interface-ConversationRecording) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/useConversationRecording.ts:25-32` |

<a id="interface-useConversationRecording"></a>

**`useConversationRecording`** · `src/frontend/features/conversation/useConversationRecording.ts:72-89` · function · ×2 files · ×2 uses

```ts
export function useConversationRecording(watch: SendWatch, {
  surface, messageCount, isStreaming, isTurnRunning, ownMessage, question, hasOutput,
}: ConversationRecording): void
```

Report the conversation while the enclosing tab is in front, and the steps of the send `watch` waits for.

<a id="interface-useSendWatch"></a>

**`useSendWatch`** · `src/frontend/features/conversation/useConversationRecording.ts:67-69` · function · ×2 files · ×2 uses

```ts
export function useSendWatch(): SendWatch
```

<a id="interface-SendWatch"></a>

**`SendWatch`** · `src/frontend/features/conversation/useConversationRecording.ts:35-42` · interface · ×1 files · ×1 uses

```ts
export interface SendWatch
```

A view's wait for the message it sent and for its answer, on behalf of the running `send`.

<a id="interface-ConversationRecording"></a>

**`ConversationRecording`** · `src/frontend/features/conversation/useConversationRecording.ts:25-32` · interface · ×0 files · ×0 uses

```ts
export interface ConversationRecording extends ConversationState
```
