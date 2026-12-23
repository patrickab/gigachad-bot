# `pi-host/src/gateway/index.ts`

HTTP routes for model completions (/v1/models, /v1/chat/completions) and provider quota (/usage).

The backend, LearnHarness and gateway-provider threads reach every model through these routes. It only translates between HTTP and package completion-bridge, which runs the completions; a preview pi-host pins every completion to one model.

Consumes:
- CompletionBridge of package completion-bridge (contract completion-bridge), by default completionBridge.ts
- PREVIEW_MODEL from previewModel.ts, passed to handleGateway

Provides:
- handleGateway for server.ts; undefined for a route that is not the gateway's
- createGateway(bridge, pinnedModel?)
- Routes and failure forms of contract completion-gateway-http

Invariants:
- With pinnedModel set, the body's model is replaced before the bridge sees it, so routing follows the pin; every other client field passes through
- /v1 failures: a CompletionError keeps its status and the upstream body when set, any other error is 500; /usage failures have no type or code and default to 502
- One signal per completion aborts on client disconnect and on response body cancel

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imports

- [`pi-host/src/gateway/completionBridge.ts`](completionBridge.ts.md)
- [`pi-host/src/gateway/previewModel.ts`](previewModel.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleGateway`](#interface-handleGateway) | constant | ×1 | ×1 | The gateway routes of this pi-host. | `pi-host/src/gateway/index.ts:110` |
| [`GatewayHandler`](#interface-GatewayHandler) | type | ×0 | ×0 |  | `pi-host/src/gateway/index.ts:25` |
| [`createGateway`](#interface-createGateway) | function | ×0 | ×0 | The gateway routes over `bridge`; `pinnedModel` replaces the model of every chat completion. | `pi-host/src/gateway/index.ts:76-107` |

<a id="interface-handleGateway"></a>

**`handleGateway`** · `pi-host/src/gateway/index.ts:110` · constant · ×1 files · ×1 uses

```ts
export const handleGateway: GatewayHandler
```

The gateway routes of this pi-host.

<a id="interface-GatewayHandler"></a>

**`GatewayHandler`** · `pi-host/src/gateway/index.ts:25` · type · ×0 files · ×0 uses

```ts
export type GatewayHandler
```

<a id="interface-createGateway"></a>

**`createGateway`** · `pi-host/src/gateway/index.ts:76-107` · function · ×0 files · ×0 uses

```ts
export function createGateway(bridge: CompletionBridge, pinnedModel?: string): GatewayHandler
```

The gateway routes over `bridge`; `pinnedModel` replaces the model of every chat completion.
