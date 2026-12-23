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

- [`pi-host/src/gateway/completions.ts`](completions.ts.md)
- [`pi-host/src/gateway/models.ts`](models.ts.md)
- [`pi-host/src/gateway/omp.ts`](omp.ts.md)
- [`pi-host/src/gateway/openai.ts`](openai.ts.md)
- [`pi-host/src/gateway/previewModel.ts`](previewModel.ts.md)
- [`pi-host/src/gateway/runtime.ts`](runtime.ts.md)
- [`pi-host/src/gateway/usage.ts`](usage.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleGateway`](#interface-handleGateway) | constant | ×1 | ×1 | Completion gateway (/v1/models, /v1/chat/completions) and /usage over Pi's runtime, Anthropic completions through OMP… | `pi-host/src/gateway/index.ts:60` |
| [`GatewayHandler`](#interface-GatewayHandler) | type | ×0 | ×0 |  | `pi-host/src/gateway/index.ts:19` |
| [`createGateway`](#interface-createGateway) | function | ×0 | ×0 | The gateway routes over `models`, resolved on first use; `omp` takes the chat completions it handles; `pinnedModel`… | `pi-host/src/gateway/index.ts:25-57` |

<a id="interface-handleGateway"></a>

**`handleGateway`** · `pi-host/src/gateway/index.ts:60` · constant · ×1 files · ×1 uses

```ts
export const handleGateway: GatewayHandler
```

Completion gateway (/v1/models, /v1/chat/completions) and /usage over Pi's runtime, Anthropic completions through OMP when installed.

<a id="interface-GatewayHandler"></a>

**`GatewayHandler`** · `pi-host/src/gateway/index.ts:19` · type · ×0 files · ×0 uses

```ts
export type GatewayHandler
```

<a id="interface-createGateway"></a>

**`createGateway`** · `pi-host/src/gateway/index.ts:25-57` · function · ×0 files · ×0 uses

```ts
export function createGateway(
  models: () => Promise<Models>,
  fetchJson?: FetchJson,
  omp?: OmpGateway,
  pinnedModel?: string,
): GatewayHandler
```

The gateway routes over `models`, resolved on first use; `omp` takes the chat completions it handles; `pinnedModel`
replaces the model of every chat completion.
