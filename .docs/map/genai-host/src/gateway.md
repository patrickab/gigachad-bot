# `genai-host/src/gateway`

?

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`completionBridge.ts`](gateway/completionBridge.ts.md) | Chooses which coding harness runs model completions here: Anthropic through OMP when installed, the rest through Pi. |
| [`extension.ts`](gateway/extension.ts.md)               | Locates the Pi extension that makes a Pi child process use this genai-host as its model provider. |
| [`index.ts`](gateway/index.ts.md)                       | Serves genai-host's OpenAI-style HTTP routes for chat completions and the model list, plus provider quota. |
| [`previewModel.ts`](gateway/previewModel.ts.md)         | Pins every model call of a genai-host to one model named in the environment, so review previews stay cheap. |

## Imported by

- [`genai-host/src/`](../src.md)
- [`genai-host/src/engine/`](engine.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PREVIEW_MODEL`](gateway/previewModel.ts.md#interface-PREVIEW_MODEL) | constant | ×1 | ×1 | This genai-host's pinned model, undefined when not pinned. | `genai-host/src/gateway/previewModel.ts:34` |
| [`completionBridge`](gateway/completionBridge.ts.md#interface-completionBridge) | constant | ×1 | ×1 | Pi's models and quota; Anthropic completions through OMP when it is installed, every other one through Pi. | `genai-host/src/gateway/completionBridge.ts:15` |
| [`handleGateway`](gateway/index.ts.md#interface-handleGateway) | constant | ×1 | ×1 | The gateway routes of this genai-host. | `genai-host/src/gateway/index.ts:110` |

**`PREVIEW_MODEL`** · `genai-host/src/gateway/previewModel.ts:34` · constant · ×1 files · ×1 uses

```ts
export const PREVIEW_MODEL: string | undefined
```

This genai-host's pinned model, undefined when not pinned.

**`completionBridge`** · `genai-host/src/gateway/completionBridge.ts:15` · constant · ×1 files · ×1 uses

```ts
export const completionBridge: CompletionBridge
```

Pi's models and quota; Anthropic completions through OMP when it is installed, every other one through Pi.

**`handleGateway`** · `genai-host/src/gateway/index.ts:110` · constant · ×1 files · ×1 uses

```ts
export const handleGateway: GatewayHandler
```

The gateway routes of this genai-host.
