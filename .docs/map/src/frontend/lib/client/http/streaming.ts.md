# `src/frontend/lib/client/http/streaming.ts`

Decodes the chat reply stream and folds its text and tool calls into the assistant message being shown.

Consumes:
- The event names and JSON payloads of the backend's chat stream

Provides:
- Decoded events, the folding of text and tool calls into a message, and closing tool calls the turn left open

Invariants:
- Once a turn ends for any reason, running tool calls have to be settled as errors, or a saved chat reloads with a spinner

Facts:
- An error event is only decoded here: its text has to end open reasoning first, and the data layer may not import the code that knows the reasoning tags, so the chat turn appends it
- The message is changed in place; the chat store publishes the copy
- Unknown event names are ignored, so the backend can add events, while malformed JSON throws and fails the turn
- A result for an unknown call id is dropped
- Usage and the end of the stream are left to the caller

## Directory

- [`src/frontend/lib/client/http/`](../http.md)

## Imports

- [`src/frontend/lib/client/http/sse.ts`](sse.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`applyChatStreamEvent`](#interface-applyChatStreamEvent) | function | ×1 | ×2 | Mutates `msg` in place; the chat store publishes the copy. | `src/frontend/lib/client/http/streaming.ts:70-88` |
| [`decodeChatStreamEvent`](#interface-decodeChatStreamEvent) | function | ×1 | ×1 | Malformed JSON throws: the stream loop's catch treats it as a failed turn, not a skipped event. | `src/frontend/lib/client/http/streaming.ts:17-36` |
| [`settleRunningToolCalls`](#interface-settleRunningToolCalls) | function | ×1 | ×1 | Terminal sweep for tool records the turn never resolved (abort, transport failure, SSE error or stream end). Marked… | `src/frontend/lib/client/http/streaming.ts:93-111` |

<a id="interface-applyChatStreamEvent"></a>

**`applyChatStreamEvent`** · `src/frontend/lib/client/http/streaming.ts:70-88` · function · ×1 files · ×2 uses

```ts
export function applyChatStreamEvent(msg: Message, event: MessageStreamEvent): void
```

Mutates `msg` in place; the chat store publishes the copy.

<a id="interface-decodeChatStreamEvent"></a>

**`decodeChatStreamEvent`** · `src/frontend/lib/client/http/streaming.ts:17-36` · function · ×1 files · ×1 uses

```ts
export function decodeChatStreamEvent(event: SSEEvent): ChatStreamEvent | null
```

Malformed JSON throws: the stream loop's catch treats it as a failed turn, not a skipped event.

<a id="interface-settleRunningToolCalls"></a>

**`settleRunningToolCalls`** · `src/frontend/lib/client/http/streaming.ts:93-111` · function · ×1 files · ×1 uses

```ts
export function settleRunningToolCalls(msg: Message, reason: string): void
```

Terminal sweep for tool records the turn never resolved (abort, transport failure,
 SSE error or stream end). Marked `error` rather than a new status so a saved chat
 reloads a stated failure instead of a spinner. Mutates `msg` in place.
