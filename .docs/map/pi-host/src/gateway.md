# `pi-host/src/gateway`

Serves model completions, the model list and provider quotas over HTTP, and holds the preview model pin.

The backend, LearnHarness and threads' gateway provider reach models here. Package completion-bridge runs the completions; this folder adds the HTTP forms, chooses the package's adapters (Pi, and OMP for Anthropic) and pins every completion to one model in a review preview. The engine bridge reads the same pin.

## Boundaries

- Imports neither Pi's SDK nor anything of OMP: both stay behind package completion-bridge

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`completionBridge.ts`](gateway/completionBridge.ts.md) | This pi-host's one `CompletionBridge`: the only place that chooses completion-bridge's adapters. |
| [`extension.ts`](gateway/extension.ts.md)               | Absolute path of the `gateway-provider` Pi extension that points a Pi child at this pi-host's `/v1`. |
| [`index.ts`](gateway/index.ts.md)                       | HTTP routes for model completions (/v1/models, /v1/chat/completions) and provider quota (/usage). |
| [`previewModel.ts`](gateway/previewModel.ts.md)         | Environment pin (GIGACHAD_PREVIEW_MODEL) that forces every model call of one pi-host onto a single model. |

## Imported by

- [`pi-host/src/`](../src.md)
- [`pi-host/src/engine/`](engine.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PREVIEW_MODEL`](gateway/previewModel.ts.md#interface-PREVIEW_MODEL) | constant | ×1 | ×1 | This pi-host's pinned model, undefined when not pinned. | `pi-host/src/gateway/previewModel.ts:34` |
| [`completionBridge`](gateway/completionBridge.ts.md#interface-completionBridge) | constant | ×1 | ×1 | Pi's models and quota; Anthropic completions through OMP when it is installed, every other one through Pi. | `pi-host/src/gateway/completionBridge.ts:15` |
| [`handleGateway`](gateway/index.ts.md#interface-handleGateway) | constant | ×1 | ×1 | The gateway routes of this pi-host. | `pi-host/src/gateway/index.ts:110` |

**`PREVIEW_MODEL`** · `pi-host/src/gateway/previewModel.ts:34` · constant · ×1 files · ×1 uses

```ts
export const PREVIEW_MODEL: string | undefined
```

This pi-host's pinned model, undefined when not pinned.

**`completionBridge`** · `pi-host/src/gateway/completionBridge.ts:15` · constant · ×1 files · ×1 uses

```ts
export const completionBridge: CompletionBridge
```

Pi's models and quota; Anthropic completions through OMP when it is installed, every other one through Pi.

**`handleGateway`** · `pi-host/src/gateway/index.ts:110` · constant · ×1 files · ×1 uses

```ts
export const handleGateway: GatewayHandler
```

The gateway routes of this pi-host.
