# `genai-host/src/gateway`

Serves language models to the app through an OpenAI-style HTTP API: chat completions, model list and provider quota.

Clients that speak the OpenAI chat API reach the models here, whichever provider or login stands behind them. The completions themselves are run by the completion-bridge package over Pi; this directory adds the HTTP side and configures the one bridge. It also answers small one-shot chores, such as choosing a folder for a note, with a cheap model.

A request arrives at the routes in `index.ts`, which hand its body on to the shared bridge from `completionBridge.ts`; when accounts run out, the bridge asks the backend for another Claude account or API key and reports what a key spent. The answer returns whole or as a stream: a failure before the first chunk keeps its HTTP status, a later one arrives inside the stream. In a review preview, an environment variable pins model calls to a cheap model (`previewModel.ts`), except for models the user picked in a model menu there, and genai-host refuses to start when the pinned model is not served.

## Boundaries

- Within genai-host, only this directory picks completion-bridge adapters
- The agent engine layer takes its pinned preview model from here

## Where to change

- Change how the completion bridge is set up, such as where it gets further accounts and API keys: `genai-host/src/gateway/completionBridge.ts`
- Change the HTTP routes, streaming or error answers for completions and quota: `genai-host/src/gateway/index.ts`
- Change which model small chores run on: `genai-host/src/gateway/cheapModel.ts`

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`cheapModel.ts`](gateway/cheapModel.ts.md)             | Asks a cheap language model one question, for small chores such as choosing a folder for a note. |
| [`completionBridge.ts`](gateway/completionBridge.ts.md) | Chooses which coding harness runs model completions here: Anthropic via OMP if set up and enabled, the rest via Pi. |
| [`extension.ts`](gateway/extension.ts.md)               | Locates the Pi extension that offers a Pi child process this genai-host's models for providers it has no login for. |
| [`index.ts`](gateway/index.ts.md)                       | Serves genai-host's OpenAI-style HTTP routes for chat completions and the model list, plus provider quota. |
| [`previewModel.ts`](gateway/previewModel.ts.md)         | Pins a genai-host's chat completions and agent threads to one model from the environment, so review previews stay cheap. |

## Imports from

- [`genai-host/src/`](../src.md)
- [`genai-host/src/tools/`](tools.md)

## Imported by

- [`genai-host/src/`](../src.md)
- [`genai-host/src/engine/`](engine.md)
- [`genai-host/src/tools/`](tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewPin`](gateway/previewModel.ts.md#interface-PreviewPin) | type | ×2 | ×3 |  | `genai-host/src/gateway/previewModel.ts:40-46` |
| [`PREVIEW_MODEL`](gateway/previewModel.ts.md#interface-PREVIEW_MODEL) | constant | ×1 | ×1 | This genai-host's pinned model, undefined when not pinned. | `genai-host/src/gateway/previewModel.ts:70` |
| [`PREVIEW_PIN`](gateway/previewModel.ts.md#interface-PREVIEW_PIN) | constant | ×1 | ×1 | This genai-host's pin, undefined when not pinned. | `genai-host/src/gateway/previewModel.ts:75-76` |
| [`askCheapModel`](gateway/cheapModel.ts.md#interface-askCheapModel) | function | ×1 | ×1 | The cheap model's answer to `request`; rejects when there is none. | `genai-host/src/gateway/cheapModel.ts:31-37` |
| [`completionBridge`](gateway/completionBridge.ts.md#interface-completionBridge) | constant | ×1 | ×1 | Everything runs on Pi, so a completion is billed to the account Pi is switched to, or to an API key once all are used… | `genai-host/src/gateway/completionBridge.ts:40-42` |
| [`handleCheapAnswer`](gateway/cheapModel.ts.md#interface-handleCheapAnswer) | function | ×1 | ×1 | The answer to a `/cheap/answers` request, `undefined` for any other path. | `genai-host/src/gateway/cheapModel.ts:40-46` |
| [`handleGateway`](gateway/index.ts.md#interface-handleGateway) | constant | ×1 | ×1 | The gateway routes of this genai-host. | `genai-host/src/gateway/index.ts:162` |

**`PreviewPin`** · `genai-host/src/gateway/previewModel.ts:40-46` · type · ×2 files · ×3 uses

```ts
export type PreviewPin
```

**`PREVIEW_MODEL`** · `genai-host/src/gateway/previewModel.ts:70` · constant · ×1 files · ×1 uses

```ts
export const PREVIEW_MODEL: string | undefined
```

This genai-host's pinned model, undefined when not pinned.

**`PREVIEW_PIN`** · `genai-host/src/gateway/previewModel.ts:75-76` · constant · ×1 files · ×1 uses

```ts
export const PREVIEW_PIN: PreviewPin | undefined
```

This genai-host's pin, undefined when not pinned.

**`askCheapModel`** · `genai-host/src/gateway/cheapModel.ts:31-37` · function · ×1 files · ×1 uses

```ts
export async function askCheapModel(request: string): Promise<string>
```

The cheap model's answer to `request`; rejects when there is none.

**`completionBridge`** · `genai-host/src/gateway/completionBridge.ts:40-42` · constant · ×1 files · ×1 uses

```ts
export const completionBridge: CompletionBridge
```

Everything runs on Pi, so a completion is billed to the account Pi is switched to, or to an API key once all are used up.

**`handleCheapAnswer`** · `genai-host/src/gateway/cheapModel.ts:40-46` · function · ×1 files · ×1 uses

```ts
export async function handleCheapAnswer(request: Request, url: URL): Promise<Response | undefined>
```

The answer to a `/cheap/answers` request, `undefined` for any other path.

**`handleGateway`** · `genai-host/src/gateway/index.ts:162` · constant · ×1 files · ×1 uses

```ts
export const handleGateway: GatewayHandler
```

The gateway routes of this genai-host.
