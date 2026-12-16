# `pi-host/src/gateway/omp.ts`

OMP gateway: Anthropic chat completions through `omp auth-gateway`, the path that worked before the Pi migration.

## Directory

- [`pi-host/src/gateway/`](../gateway.md)

## Imported by

- [`pi-host/src/gateway/index.ts`](index.ts.md)
- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OmpGateway`](#interface-OmpGateway) | type | ×1 | ×1 |  | `pi-host/src/gateway/omp.ts:17-20` |
| [`ompGateway`](#interface-ompGateway) | function | ×1 | ×1 | The OMP gateway, or undefined when `omp` or its credential store is missing or `PI_HOST_OMP_GATEWAY=0`. | `pi-host/src/gateway/omp.ts:67-101` |
| [`stopOmp`](#interface-stopOmp) | function | ×1 | ×1 | Stop the OMP services this process started. | `pi-host/src/gateway/omp.ts:62-64` |

<a id="interface-OmpGateway"></a>

**`OmpGateway`** · `pi-host/src/gateway/omp.ts:17-20` · type · ×1 files · ×1 uses

```ts
export type OmpGateway
```

<a id="interface-ompGateway"></a>

**`ompGateway`** · `pi-host/src/gateway/omp.ts:67-101` · function · ×1 files · ×1 uses

```ts
export function ompGateway(): OmpGateway | undefined
```

The OMP gateway, or undefined when `omp` or its credential store is missing or `PI_HOST_OMP_GATEWAY=0`.

<a id="interface-stopOmp"></a>

**`stopOmp`** · `pi-host/src/gateway/omp.ts:62-64` · function · ×1 files · ×1 uses

```ts
export function stopOmp(): void
```

Stop the OMP services this process started.
