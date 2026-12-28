# `src/frontend/lib/client/http/streaming.ts`

Decodes the chat reply stream and keeps the tool calls of the assistant message in step with it.

Consumes:
- The event names and JSON payloads of the backend's chat stream

Provides:
- Decoded events, the folding of tool calls, their progress and results into a message, and closing tool calls the turn left open

Invariants:
- Once a turn ends for any reason, running tool calls have to be settled as errors, or a saved chat reloads with a spinner

Facts:
- Text, usage, error and the end of the stream are only decoded here: the caller handles them
- An error's text has to end open reasoning first, and the data layer may not import the code that knows the reasoning tags, so the chat turn appends it
- The message is changed in place; the chat store publishes the copy
- Unknown event names are ignored, so the backend can add events, while malformed JSON throws and fails the turn
- Progress or a result for an unknown call id is dropped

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
| [`applyToolCallEvent`](#interface-applyToolCallEvent) | function | ×1 | ×1 | Changes the tool calls of `msg` in place; progress or a result of a call it does not hold is dropped. | `src/frontend/lib/client/http/streaming.ts:63-75` |
| [`decodeChatStreamEvent`](#interface-decodeChatStreamEvent) | function | ×1 | ×1 | Null for an event name this app does not know, as a newer backend may send. Throws on malformed JSON. | `src/frontend/lib/client/http/streaming.ts:18-37` |
| [`settleRunningToolCalls`](#interface-settleRunningToolCalls) | function | ×1 | ×1 | Ends the tool calls of `msg` that still run as failed with `reason`, in place. | `src/frontend/lib/client/http/streaming.ts:78-96` |

<a id="interface-applyToolCallEvent"></a>

**`applyToolCallEvent`** · `src/frontend/lib/client/http/streaming.ts:63-75` · function · ×1 files · ×1 uses

```ts
export function applyToolCallEvent(msg: Message, event: ToolCallEvent): void
```

Changes the tool calls of `msg` in place; progress or a result of a call it does not hold is dropped.

<a id="interface-decodeChatStreamEvent"></a>

**`decodeChatStreamEvent`** · `src/frontend/lib/client/http/streaming.ts:18-37` · function · ×1 files · ×1 uses

```ts
export function decodeChatStreamEvent(event: SSEEvent): ChatStreamEvent | null
```

Null for an event name this app does not know, as a newer backend may send. Throws on malformed JSON.

<a id="interface-settleRunningToolCalls"></a>

**`settleRunningToolCalls`** · `src/frontend/lib/client/http/streaming.ts:78-96` · function · ×1 files · ×1 uses

```ts
export function settleRunningToolCalls(msg: Message, reason: string): void
```

Ends the tool calls of `msg` that still run as failed with `reason`, in place.
