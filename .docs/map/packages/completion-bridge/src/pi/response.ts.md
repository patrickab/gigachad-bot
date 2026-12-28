# `packages/completion-bridge/src/pi/response.ts`

Translates the answers of Pi's model library into OpenAI-style completions and stream chunks.

It is the outbound half of the Pi adapter's mapping, for whole answers and for streams, with reasoning text, signed thinking blocks, tool calls and token usage.

Consumes:
- A finished pi-ai message or a pi-ai event stream

Provides:
- A completion, or a chunk stream that never throws: a failure is its last value
- Token usage with the total cost Pi counted for the call (`cost_usd`)
- A final usage chunk with empty choices, only when asked for

Invariants:
- Each signed thinking block is sent once: at its end, or with the final message for providers that settle the signature only there
- Tool calls are numbered by their own order, not by their position among the content blocks

Facts:
- A streamed signed thinking block comes in a chunk of its own, without `reasoning_content`
- Unsigned thinking appears as reasoning text only, without a block
- Prompt tokens include cache reads and cache writes

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/completion-bridge/src/pi/completions.ts`](completions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toChunks`](#interface-toChunks) | function | ×1 | ×1 | Never throws: a failure is the last value, a `StreamFailure`. | `packages/completion-bridge/src/pi/response.ts:61-123` |
| [`toCompletion`](#interface-toCompletion) | function | ×1 | ×1 |  | `packages/completion-bridge/src/pi/response.ts:29-58` |

<a id="interface-toChunks"></a>

**`toChunks`** · `packages/completion-bridge/src/pi/response.ts:61-123` · function · ×1 files · ×1 uses

```ts
export async function* toChunks(
  events: AsyncIterable<AssistantMessageEvent>,
  id: string,
  modelId: string,
  includeUsage: boolean,
): AsyncGenerator<CompletionChunk | StreamFailure>
```

Never throws: a failure is the last value, a `StreamFailure`.

<a id="interface-toCompletion"></a>

**`toCompletion`** · `packages/completion-bridge/src/pi/response.ts:29-58` · function · ×1 files · ×1 uses

```ts
export function toCompletion(message: AssistantMessage, id: string, modelId: string): Completion
```
