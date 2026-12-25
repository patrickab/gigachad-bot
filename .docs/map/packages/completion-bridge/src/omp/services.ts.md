# `packages/completion-bridge/src/omp/services.ts`

Finds the installed OMP tool and starts and stops its two local services: credential broker and gateway.

Completions through OMP need a broker that holds the credentials and a gateway that serves them. Both are started on the first completion, or reused when something already listens on their address, and started again when the adapter finds the broker or the gateway gone.

Consumes:
- The `omp` binary on `PATH` and its credential store `agent/agent.db` under `PI_CONFIG_DIR` (default `~/.omp`)
- `GENAI_HOST_OMP_GATEWAY` (`0` switches OMP off) and the bind addresses `GENAI_HOST_OMP_BROKER_BIND` and `GENAI_HOST_OMP_GATEWAY_BIND`

Provides:
- The gateway's bearer token once both services answered
- Whether the broker's address answers
- A new start after a lost one, which starts only the services that no longer listen

Invariants:
- Only services this instance started are stopped; ones already listening are reused
- The broker is up before the gateway starts, which gets the broker's address and token through its environment
- A failed start is forgotten, so the next call tries again; concurrent calls share one start
- A restart names the start whose service was lost: only the first caller to report it discards it, the others join the new start
- A stopped instance spawns no service

State:
- The started child processes and the pending or resolved token, in memory per instance

Facts:
- The broker is checked again after the gateway answers: a process shutting down ends both services at once, and its broker can still answer the first check
- The port is probed after the check for an exited child: a racing instance that won the port makes the own child exit, which is no failure
- Whatever listens on the address is taken for the OMP service; nothing verifies it
- A service gets 120 seconds to answer before its start fails; when its process exits sooner and nothing answers on the address, the start fails at once
- The gateway token is read from a file the gateway writes, so it is read only after the gateway answers

## Directory

- [`packages/completion-bridge/src/omp/`](../omp.md)

## Imported by

- [`packages/completion-bridge/src/omp/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OmpAddresses`](#interface-OmpAddresses) | type | ×1 | ×1 | Where the two services listen, each as `&lt;host>:&lt;port>`. | `packages/completion-bridge/src/omp/services.ts:17` |
| [`OmpEnvironment`](#interface-OmpEnvironment) | type | ×1 | ×1 | The variables OMP is found and configured by; the services inherit them all. | `packages/completion-bridge/src/omp/services.ts:14` |
| [`OmpServices`](#interface-OmpServices) | class | ×1 | ×1 |  | `packages/completion-bridge/src/omp/services.ts:55-131` |
| [`findOmp`](#interface-findOmp) | function | ×1 | ×1 | The installed OMP, or undefined when `omp` or its credential store is missing or `GENAI_HOST_OMP_GATEWAY=0`. | `packages/completion-bridge/src/omp/services.ts:30-42` |
| [`OmpInstallation`](#interface-OmpInstallation) | type | ×0 | ×0 |  | `packages/completion-bridge/src/omp/services.ts:19-27` |

<a id="interface-OmpAddresses"></a>

**`OmpAddresses`** · `packages/completion-bridge/src/omp/services.ts:17` · type · ×1 files · ×1 uses

```ts
export type OmpAddresses
```

Where the two services listen, each as `<host>:<port>`.

<a id="interface-OmpEnvironment"></a>

**`OmpEnvironment`** · `packages/completion-bridge/src/omp/services.ts:14` · type · ×1 files · ×1 uses

```ts
export type OmpEnvironment
```

The variables OMP is found and configured by; the services inherit them all.

<a id="interface-OmpServices"></a>

**`OmpServices`** · `packages/completion-bridge/src/omp/services.ts:55-131` · class · ×1 files · ×1 uses

```ts
export class OmpServices
```

<a id="interface-findOmp"></a>

**`findOmp`** · `packages/completion-bridge/src/omp/services.ts:30-42` · function · ×1 files · ×1 uses

```ts
export function findOmp(addresses: OmpAddresses, environment: OmpEnvironment): OmpInstallation | undefined
```

The installed OMP, or undefined when `omp` or its credential store is missing or `GENAI_HOST_OMP_GATEWAY=0`.

<a id="interface-OmpInstallation"></a>

**`OmpInstallation`** · `packages/completion-bridge/src/omp/services.ts:19-27` · type · ×0 files · ×0 uses

```ts
export type OmpInstallation
```
