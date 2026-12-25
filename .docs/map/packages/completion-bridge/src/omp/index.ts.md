# `packages/completion-bridge/src/omp/index.ts`

Adapter that runs Anthropic chat completions through the OMP command-line tool's local gateway.
Entry: Package entry `completion-bridge/omp`: creates the OMP adapter

OMP sends subscription requests as its own client, which Pi's SDK alone does not, so Anthropic models go through it when it is installed. The adapter starts OMP's services on the first call, forwards the request to the local gateway and hands back its answer.

Consumes:
- The gateway's OpenAI-compatible endpoint at its configured address, on loopback unless `GENAI_HOST_OMP_GATEWAY_BIND` names another host, with the bearer token the services provide

Provides:
- A completion adapter, or nothing when OMP or its credential store is missing or it is switched off
- Upstream errors with their status and their whole JSON body
- A broker that no longer listens is started again before the request is sent
- A request whose connection the gateway refuses is sent once more after the services were started again

Invariants:
- Request and answer pass through as they are: no field is validated, added or dropped
- An aborted call stops waiting for the services, but their start goes on for the next call
- Only a refused connection leads to a second send; an abort, an error status or a connection lost later does not, as the provider may already have answered

Facts:
- The broker is checked on every completion: a gateway outlives its broker and still accepts, and fails only once its cached access token expires
- The gateway answers 200 to a stream before it asks the provider, so a refused streamed request arrives as a role-only chunk and a failure without a status, not as a rejection
- A refused connection is recognised by the error code `ECONNREFUSED` that Bun's fetch sets

## Directory

- [`packages/completion-bridge/src/omp/`](../omp.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/completion-bridge/src/omp/chunks.ts`](chunks.ts.md)
- [`packages/completion-bridge/src/omp/services.ts`](services.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OmpAddresses`](services.ts.md#interface-OmpAddresses) | re-export | ×0 | ×0 | from packages/completion-bridge/src/omp/services.ts | `packages/completion-bridge/src/omp/index.ts:14` |
| [`OmpBridgeOptions`](#interface-OmpBridgeOptions) | type | ×0 | ×0 |  | `packages/completion-bridge/src/omp/index.ts:16-21` |
| [`createOmpBridge`](#interface-createOmpBridge) | function | ×0 | ×0 | Completions through the OMP gateway, or undefined when `omp` or its credential store is missing or… | `packages/completion-bridge/src/omp/index.ts:57-89` |

<a id="interface-OmpAddresses"></a>

**`OmpAddresses`** · `packages/completion-bridge/src/omp/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`packages/completion-bridge/src/omp/services.ts`](services.ts.md#interface-OmpAddresses)

<a id="interface-OmpBridgeOptions"></a>

**`OmpBridgeOptions`** · `packages/completion-bridge/src/omp/index.ts:16-21` · type · ×0 files · ×0 uses

```ts
export type OmpBridgeOptions
```

<a id="interface-createOmpBridge"></a>

**`createOmpBridge`** · `packages/completion-bridge/src/omp/index.ts:57-89` · function · ×0 files · ×0 uses

```ts
export function createOmpBridge({ addresses, environment = process.env }: OmpBridgeOptions): Completer | undefined
```

Completions through the OMP gateway, or undefined when `omp` or its credential store is missing or `GENAI_HOST_OMP_GATEWAY=0`.
