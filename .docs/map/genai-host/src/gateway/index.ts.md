# `genai-host/src/gateway/index.ts`

Completion gateway and quota over HTTP: `GET /v1/models`, `POST /v1/chat/completions`, `GET /usage` (contract…

## Directory

- [`genai-host/src/gateway/`](../gateway.md)

## Imports

- [`genai-host/src/gateway/completionBridge.ts`](completionBridge.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](previewModel.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleGateway`](#interface-handleGateway) | constant | ×1 | ×1 | The gateway routes of this genai-host. | `genai-host/src/gateway/index.ts:110` |
| [`GatewayHandler`](#interface-GatewayHandler) | type | ×0 | ×0 |  | `genai-host/src/gateway/index.ts:25` |
| [`createGateway`](#interface-createGateway) | function | ×0 | ×0 | The gateway routes over `bridge`; `pinnedModel` replaces the model of every chat completion. | `genai-host/src/gateway/index.ts:76-107` |

<a id="interface-handleGateway"></a>

**`handleGateway`** · `genai-host/src/gateway/index.ts:110` · constant · ×1 files · ×1 uses

```ts
export const handleGateway: GatewayHandler
```

The gateway routes of this genai-host.

<a id="interface-GatewayHandler"></a>

**`GatewayHandler`** · `genai-host/src/gateway/index.ts:25` · type · ×0 files · ×0 uses

```ts
export type GatewayHandler
```

<a id="interface-createGateway"></a>

**`createGateway`** · `genai-host/src/gateway/index.ts:76-107` · function · ×0 files · ×0 uses

```ts
export function createGateway(bridge: CompletionBridge, pinnedModel?: string): GatewayHandler
```

The gateway routes over `bridge`; `pinnedModel` replaces the model of every chat completion.
