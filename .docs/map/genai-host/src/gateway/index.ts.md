# `genai-host/src/gateway/index.ts`

Serves genai-host's OpenAI-style HTTP routes for chat completions and the model list, plus provider quota.

Clients that speak the OpenAI chat API reach the models through these routes. The file only translates between HTTP and the completion bridge, which runs the completion and knows catalogue and quota; in a preview it also takes the models a user picked.

Consumes:
- A completion bridge that answers either one whole completion or a stream of chunks, and reads and resets quota
- The preview model pin: while set, it decides which model a chat completion runs on

Provides:
- GET /v1/models, POST /v1/chat/completions (JSON or server-sent events), GET /usage (`refresh=1` asks for fresh quota), POST /usage/reset, and in a preview GET and POST /preview/models; no answer for any other route
- A factory that takes any bridge, so tests run without real models

Invariants:
- The request body reaches the bridge as the client sent it, apart from the pinned model
- A failure before the first chunk keeps its HTTP status; a later one is a frame inside the 200 stream, before [DONE]
- The signal given to the bridge aborts both when the client disconnects and when the response body is cancelled

Facts:
- The body is parsed as JSON but not validated, so what happens to a field the bridge's adapter does not read is the adapter's matter
- Cancelling the response does not end the chunk iterator itself: the bridge has to stop on the abort signal
- On the completion routes an upstream's own error body is passed through unchanged, and only without one is an OpenAI-style error built; the usage routes answer their own {message, status} error and drop such a body
- An error of unknown status answers 500 on the completion routes but 502 on the usage routes

## Directory

- [`genai-host/src/gateway/`](../gateway.md)

## Imports

- [`genai-host/src/gateway/completionBridge.ts`](completionBridge.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](previewModel.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleGateway`](#interface-handleGateway) | constant | ×1 | ×1 | The gateway routes of this genai-host. | `genai-host/src/gateway/index.ts:135` |
| [`GatewayHandler`](#interface-GatewayHandler) | type | ×0 | ×0 |  | `genai-host/src/gateway/index.ts:26` |
| [`createGateway`](#interface-createGateway) | function | ×0 | ×0 | The gateway routes over `bridge`; `pin` decides the model of every chat completion. | `genai-host/src/gateway/index.ts:77-132` |

<a id="interface-handleGateway"></a>

**`handleGateway`** · `genai-host/src/gateway/index.ts:135` · constant · ×1 files · ×1 uses

```ts
export const handleGateway: GatewayHandler
```

The gateway routes of this genai-host.

<a id="interface-GatewayHandler"></a>

**`GatewayHandler`** · `genai-host/src/gateway/index.ts:26` · type · ×0 files · ×0 uses

```ts
export type GatewayHandler
```

<a id="interface-createGateway"></a>

**`createGateway`** · `genai-host/src/gateway/index.ts:77-132` · function · ×0 files · ×0 uses

```ts
export function createGateway(bridge: CompletionBridge, pin?: PreviewPin): GatewayHandler
```

The gateway routes over `bridge`; `pin` decides the model of every chat completion.
