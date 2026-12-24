# `packages/completion-bridge/src/omp/services.ts`

The two OMP services completions run through: `omp auth-broker` (holds the credentials) and `omp auth-gateway` (serves…

## Directory

- [`packages/completion-bridge/src/omp/`](../omp.md)

## Imported by

- [`packages/completion-bridge/src/omp/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OmpEnvironment`](#interface-OmpEnvironment) | type | ×1 | ×1 | The variables OMP is found and configured by; the services inherit them all. | `packages/completion-bridge/src/omp/services.ts:12` |
| [`OmpServices`](#interface-OmpServices) | class | ×1 | ×1 |  | `packages/completion-bridge/src/omp/services.ts:50-114` |
| [`findOmp`](#interface-findOmp) | function | ×1 | ×1 | The installed OMP, or undefined when `omp` or its credential store is missing or `GENAI_HOST_OMP_GATEWAY=0`. | `packages/completion-bridge/src/omp/services.ts:25-37` |
| [`OmpInstallation`](#interface-OmpInstallation) | type | ×0 | ×0 |  | `packages/completion-bridge/src/omp/services.ts:14-22` |

<a id="interface-OmpEnvironment"></a>

**`OmpEnvironment`** · `packages/completion-bridge/src/omp/services.ts:12` · type · ×1 files · ×1 uses

```ts
export type OmpEnvironment
```

The variables OMP is found and configured by; the services inherit them all.

<a id="interface-OmpServices"></a>

**`OmpServices`** · `packages/completion-bridge/src/omp/services.ts:50-114` · class · ×1 files · ×1 uses

```ts
export class OmpServices
```

<a id="interface-findOmp"></a>

**`findOmp`** · `packages/completion-bridge/src/omp/services.ts:25-37` · function · ×1 files · ×1 uses

```ts
export function findOmp(environment: OmpEnvironment): OmpInstallation | undefined
```

The installed OMP, or undefined when `omp` or its credential store is missing or `GENAI_HOST_OMP_GATEWAY=0`.

<a id="interface-OmpInstallation"></a>

**`OmpInstallation`** · `packages/completion-bridge/src/omp/services.ts:14-22` · type · ×0 files · ×0 uses

```ts
export type OmpInstallation
```
