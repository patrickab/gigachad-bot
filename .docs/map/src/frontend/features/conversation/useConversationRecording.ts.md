# `src/frontend/features/conversation/useConversationRecording.ts`

Reports the conversation in front to the performance records, including how long a sent message and its answer take.

Consumes:
- The view's message counts, streaming and turn state, and whether its app tab is in front
- The page-wide performance records

Provides:
- A send watch the view starts as it sends a message and ends when the message is refused or taken back

Invariants:
- Only the view in the frontmost tab reports

State:
- What the view showed at the send, in the watch held by the view

Facts:
- The wait for a send ends unrecorded when its view leaves the front, or when the turn that read the message ends without output
- A turn ending before the message was read is an earlier one, so a queued follow-up goes on waiting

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
| [`useConversationRecording`](#interface-useConversationRecording) | function | ×2 | ×2 | Report the conversation while the enclosing tab is in front, and the steps of the send `watch` waits for. | `src/frontend/features/conversation/useConversationRecording.ts:67-84` |
| [`useSendWatch`](#interface-useSendWatch) | function | ×2 | ×2 |  | `src/frontend/features/conversation/useConversationRecording.ts:62-64` |
| [`SendWatch`](#interface-SendWatch) | interface | ×1 | ×1 | A view's wait for the message it sends and for its answer. | `src/frontend/features/conversation/useConversationRecording.ts:29-36` |
| [`ConversationRecording`](#interface-ConversationRecording) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/useConversationRecording.ts:20-26` |

<a id="interface-useConversationRecording"></a>

**`useConversationRecording`** · `src/frontend/features/conversation/useConversationRecording.ts:67-84` · function · ×2 files · ×2 uses

```ts
export function useConversationRecording(watch: SendWatch, {
  surface, messageCount, isStreaming, isTurnRunning, ownMessage, question, hasOutput,
}: ConversationRecording): void
```

Report the conversation while the enclosing tab is in front, and the steps of the send `watch` waits for.

<a id="interface-useSendWatch"></a>

**`useSendWatch`** · `src/frontend/features/conversation/useConversationRecording.ts:62-64` · function · ×2 files · ×2 uses

```ts
export function useSendWatch(): SendWatch
```

<a id="interface-SendWatch"></a>

**`SendWatch`** · `src/frontend/features/conversation/useConversationRecording.ts:29-36` · interface · ×1 files · ×1 uses

```ts
export interface SendWatch
```

A view's wait for the message it sends and for its answer.

<a id="interface-ConversationRecording"></a>

**`ConversationRecording`** · `src/frontend/features/conversation/useConversationRecording.ts:20-26` · interface · ×0 files · ×0 uses

```ts
export interface ConversationRecording extends ConversationState
```
