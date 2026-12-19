# `pi-host/src/gateway/index.ts`

OpenAI-compatible completion gateway (/v1/models, /v1/chat/completions) and /usage over Pi's model runtime.

Independent of Pi RPC sessions; uses Pi's ModelRuntime for provider access, optionally OMP for Anthropic.

Consumes:
- Pi ModelRuntime
- OMP gateway

Provides:
- handleGateway
- createGateway

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imports

- [`pi-host/src/gateway/completions.ts`](completions.ts.md)
- [`pi-host/src/gateway/models.ts`](models.ts.md)
- [`pi-host/src/gateway/omp.ts`](omp.ts.md)
- [`pi-host/src/gateway/openai.ts`](openai.ts.md)
- [`pi-host/src/gateway/runtime.ts`](runtime.ts.md)
- [`pi-host/src/gateway/usage.ts`](usage.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleGateway`](#interface-handleGateway) | constant | ×1 | ×1 | Completion gateway (/v1/models, /v1/chat/completions) and /usage over Pi's runtime, Anthropic completions through OMP… | `pi-host/src/gateway/index.ts:45` |
| [`GatewayHandler`](#interface-GatewayHandler) | type | ×0 | ×0 |  | `pi-host/src/gateway/index.ts:16` |
| [`createGateway`](#interface-createGateway) | function | ×0 | ×0 | The gateway routes over `models`, resolved on first use; `omp` takes the chat completions it handles. | `pi-host/src/gateway/index.ts:19-42` |

<a id="interface-handleGateway"></a>

**`handleGateway`** · `pi-host/src/gateway/index.ts:45` · constant · ×1 files · ×1 uses

```ts
export const handleGateway: GatewayHandler
```

Completion gateway (/v1/models, /v1/chat/completions) and /usage over Pi's runtime, Anthropic completions through OMP when installed.

<a id="interface-GatewayHandler"></a>

**`GatewayHandler`** · `pi-host/src/gateway/index.ts:16` · type · ×0 files · ×0 uses

```ts
export type GatewayHandler
```

<a id="interface-createGateway"></a>

**`createGateway`** · `pi-host/src/gateway/index.ts:19-42` · function · ×0 files · ×0 uses

```ts
export function createGateway(models: () => Promise<Models>, fetchJson?: FetchJson, omp?: OmpGateway): GatewayHandler
```

The gateway routes over `models`, resolved on first use; `omp` takes the chat completions it handles.
