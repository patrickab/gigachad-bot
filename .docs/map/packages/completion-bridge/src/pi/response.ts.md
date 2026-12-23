# `packages/completion-bridge/src/pi/response.ts`

pi-ai results -> completions and completion chunks.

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
