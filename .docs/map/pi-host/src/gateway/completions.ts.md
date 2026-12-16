# `pi-host/src/gateway/completions.ts`

`POST /v1/chat/completions`: OpenAI chat completions over pi-ai, stream and non-stream.

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imports

- [`pi-host/src/gateway/models.ts`](models.ts.md)
- [`pi-host/src/gateway/openai.ts`](openai.ts.md)
- [`pi-host/src/gateway/request.ts`](request.ts.md)
- [`pi-host/src/gateway/response.ts`](response.ts.md)

## Imported by

- [`pi-host/src/gateway/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`chatCompletions`](#interface-chatCompletions) | function | ×1 | ×1 | Run one chat completion; errors are thrown as `HttpError` for the router to render. | `pi-host/src/gateway/completions.ts:18-41` |

<a id="interface-chatCompletions"></a>

**`chatCompletions`** · `pi-host/src/gateway/completions.ts:18-41` · function · ×1 files · ×1 uses

```ts
export async function chatCompletions(models: Models, body: OpenAIRequest, requestSignal: AbortSignal): Promise<Response>
```

Run one chat completion; errors are thrown as `HttpError` for the router to render.
