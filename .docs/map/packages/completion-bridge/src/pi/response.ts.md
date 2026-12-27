# `packages/completion-bridge/src/pi/response.ts`

Translates the answers of Pi's model library into OpenAI-style completions and stream chunks.

It is the outbound half of the Pi adapter's mapping, for whole answers and for streams, with reasoning text, signed thinking blocks, tool calls and token usage.

Consumes:
- A finished pi-ai message or a pi-ai event stream

Provides:
- A completion, or a chunk stream that never throws: a failure is its last value
- A final usage chunk with empty choices, only when asked for

Invariants:
- Each signed thinking block is sent once: at its end, or with the final message for providers that settle the signature only there
- Tool calls are numbered by their own order, not by their position among the content blocks

Facts:
- A chunk that holds only thinking blocks also carries an empty `reasoning_content`; the comment gives LiteLLM's empty-chunk filter as the reason, while the app's Python backend reads streams with the `openai` SDK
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
| [`toChunks`](#interface-toChunks) | function | ×1 | ×1 | The chunks of a pi-ai event stream. | `packages/completion-bridge/src/pi/response.ts:64-128` |
| [`toCompletion`](#interface-toCompletion) | function | ×1 | ×1 | The non-stream completion for a finished message. | `packages/completion-bridge/src/pi/response.ts:32-61` |

<a id="interface-toChunks"></a>

**`toChunks`** · `packages/completion-bridge/src/pi/response.ts:64-128` · function · ×1 files · ×1 uses

```ts
export async function* toChunks(
  events: AsyncIterable<AssistantMessageEvent>,
  id: string,
  modelId: string,
  includeUsage: boolean,
): AsyncGenerator<CompletionChunk | StreamFailure>
```

The chunks of a pi-ai event stream.

<a id="interface-toCompletion"></a>

**`toCompletion`** · `packages/completion-bridge/src/pi/response.ts:32-61` · function · ×1 files · ×1 uses

```ts
export function toCompletion(message: AssistantMessage, id: string, modelId: string): Completion
```

The non-stream completion for a finished message.
