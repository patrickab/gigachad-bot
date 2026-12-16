# `pi-host/src/gateway/response.ts`

pi-ai results -> OpenAI chat-completion bodies and SSE chunks.

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imports

- [`pi-host/src/gateway/openai.ts`](openai.ts.md)

## Imported by

- [`pi-host/src/gateway/completions.ts`](completions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`completionBody`](#interface-completionBody) | function | ×1 | ×1 | The non-stream `chat.completion` body for a finished message. | `pi-host/src/gateway/response.ts:32-61` |
| [`sseStream`](#interface-sseStream) | function | ×1 | ×1 | OpenAI SSE for a pi-ai event stream; `onCancel` fires when the client goes away. | `pi-host/src/gateway/response.ts:64-144` |

<a id="interface-completionBody"></a>

**`completionBody`** · `pi-host/src/gateway/response.ts:32-61` · function · ×1 files · ×1 uses

```ts
export function completionBody(message: AssistantMessage, id: string, modelId: string)
```

The non-stream `chat.completion` body for a finished message.

<a id="interface-sseStream"></a>

**`sseStream`** · `pi-host/src/gateway/response.ts:64-144` · function · ×1 files · ×1 uses

```ts
export function sseStream(
  events: AsyncIterable<AssistantMessageEvent>,
  id: string,
  modelId: string,
  includeUsage: boolean,
  onCancel: () => void,
): ReadableStream<Uint8Array>
```

OpenAI SSE for a pi-ai event stream; `onCancel` fires when the client goes away.
