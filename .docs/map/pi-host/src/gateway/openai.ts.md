# `pi-host/src/gateway/openai.ts`

OpenAI chat-completions wire types the gateway accepts and the HTTP error it maps to a status.

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imported by

- [`pi-host/src/gateway/completions.ts`](completions.ts.md)
- [`pi-host/src/gateway/index.ts`](index.ts.md)
- [`pi-host/src/gateway/models.ts`](models.ts.md)
- [`pi-host/src/gateway/previewModel.ts`](previewModel.ts.md)
- [`pi-host/src/gateway/request.ts`](request.ts.md)
- [`pi-host/src/gateway/response.ts`](response.ts.md)
- [`pi-host/src/gateway/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HttpError`](#interface-HttpError) | class | ×6 | ×10 | An error that leaves the gateway with its own HTTP status. | `pi-host/src/gateway/openai.ts:45-52` |
| [`OpenAIRequest`](#interface-OpenAIRequest) | type | ×3 | ×4 |  | `pi-host/src/gateway/openai.ts:31-42` |
| [`OpenAIMessage`](#interface-OpenAIMessage) | type | ×1 | ×3 |  | `pi-host/src/gateway/openai.ts:18-24` |
| [`OpenAIThinkingBlock`](#interface-OpenAIThinkingBlock) | type | ×1 | ×2 | LiteLLM's Anthropic convention: signed thinking carried across turns. | `pi-host/src/gateway/openai.ts:14-16` |
| [`errorResponse`](#interface-errorResponse) | function | ×1 | ×1 | OpenAI-style error body; `HttpError` keeps its status, anything else is a 500. | `pi-host/src/gateway/openai.ts:55-59` |
| [`OpenAIPart`](#interface-OpenAIPart) | type | ×0 | ×0 |  | `pi-host/src/gateway/openai.ts:9` |
| [`OpenAITool`](#interface-OpenAITool) | type | ×0 | ×0 |  | `pi-host/src/gateway/openai.ts:26-29` |
| [`OpenAIToolCall`](#interface-OpenAIToolCall) | type | ×0 | ×0 |  | `pi-host/src/gateway/openai.ts:11` |

<a id="interface-HttpError"></a>

**`HttpError`** · `pi-host/src/gateway/openai.ts:45-52` · class · ×6 files · ×10 uses

```ts
export class HttpError extends Error
```

An error that leaves the gateway with its own HTTP status.

<a id="interface-OpenAIRequest"></a>

**`OpenAIRequest`** · `pi-host/src/gateway/openai.ts:31-42` · type · ×3 files · ×4 uses

```ts
export type OpenAIRequest
```

<a id="interface-OpenAIMessage"></a>

**`OpenAIMessage`** · `pi-host/src/gateway/openai.ts:18-24` · type · ×1 files · ×3 uses

```ts
export type OpenAIMessage
```

<a id="interface-OpenAIThinkingBlock"></a>

**`OpenAIThinkingBlock`** · `pi-host/src/gateway/openai.ts:14-16` · type · ×1 files · ×2 uses

```ts
export type OpenAIThinkingBlock
```

LiteLLM's Anthropic convention: signed thinking carried across turns.

<a id="interface-errorResponse"></a>

**`errorResponse`** · `pi-host/src/gateway/openai.ts:55-59` · function · ×1 files · ×1 uses

```ts
export function errorResponse(error: unknown): Response
```

OpenAI-style error body; `HttpError` keeps its status, anything else is a 500.

<a id="interface-OpenAIPart"></a>

**`OpenAIPart`** · `pi-host/src/gateway/openai.ts:9` · type · ×0 files · ×0 uses

```ts
export type OpenAIPart
```

<a id="interface-OpenAITool"></a>

**`OpenAITool`** · `pi-host/src/gateway/openai.ts:26-29` · type · ×0 files · ×0 uses

```ts
export type OpenAITool
```

<a id="interface-OpenAIToolCall"></a>

**`OpenAIToolCall`** · `pi-host/src/gateway/openai.ts:11` · type · ×0 files · ×0 uses

```ts
export type OpenAIToolCall
```
