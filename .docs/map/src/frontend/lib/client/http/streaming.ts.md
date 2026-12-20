# `src/frontend/lib/client/http/streaming.ts`

Decodes the chat stream's SSE events and folds them into the streamed assistant message.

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
