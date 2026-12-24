# `genai-host/src/gateway`

?

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`completionBridge.ts`](gateway/completionBridge.ts.md) | This genai-host's one `CompletionBridge`: the only place that chooses completion-bridge's adapters. |
| [`extension.ts`](gateway/extension.ts.md)               | Absolute path of the `gateway-provider` Pi extension that points a Pi child at this genai-host's `/v1`. |
| [`index.ts`](gateway/index.ts.md)                       | Completion gateway and quota over HTTP: `GET /v1/models`, `POST /v1/chat/completions`, `GET /usage` (contract… |
| [`previewModel.ts`](gateway/previewModel.ts.md)         | The preview model pin (contract preview-model-pin): `GIGACHAD_PREVIEW_MODEL` names the one model every model call of… |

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
