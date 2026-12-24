# `packages/completion-bridge/src/omp/index.ts`

Entry `completion-bridge/omp`: Anthropic chat completions through `omp auth-gateway`.

## Directory

- [`packages/completion-bridge/src/omp/`](../omp.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/completion-bridge/src/omp/chunks.ts`](chunks.ts.md)
- [`packages/completion-bridge/src/omp/services.ts`](services.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OmpBridgeOptions`](#interface-OmpBridgeOptions) | type | ×0 | ×0 |  | `packages/completion-bridge/src/omp/index.ts:11-14` |
| [`createOmpBridge`](#interface-createOmpBridge) | function | ×0 | ×0 | Completions through the OMP gateway, or undefined when `omp` or its credential store is missing or… | `packages/completion-bridge/src/omp/index.ts:46-68` |

<a id="interface-OmpBridgeOptions"></a>

**`OmpBridgeOptions`** · `packages/completion-bridge/src/omp/index.ts:11-14` · type · ×0 files · ×0 uses

```ts
export type OmpBridgeOptions
```

<a id="interface-createOmpBridge"></a>

**`createOmpBridge`** · `packages/completion-bridge/src/omp/index.ts:46-68` · function · ×0 files · ×0 uses

```ts
export function createOmpBridge({ environment = process.env }: OmpBridgeOptions = {}): Completer | undefined
```

Completions through the OMP gateway, or undefined when `omp` or its credential store is missing or `GENAI_HOST_OMP_GATEWAY=0`.
