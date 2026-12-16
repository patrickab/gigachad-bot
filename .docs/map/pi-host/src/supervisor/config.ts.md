# `pi-host/src/supervisor/config.ts`

Supervisor configuration from the environment.

## Directory

- [`pi-host/src/supervisor/`](../supervisor.md)

## Imports

- [`pi-host/src/auth.ts`](../auth.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)
- [`pi-host/src/supervisor/host.ts`](host.ts.md)
- [`pi-host/src/supervisor/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SupervisorConfig`](#interface-SupervisorConfig) | type | ×2 | ×2 |  | `pi-host/src/supervisor/config.ts:14-31` |
| [`loadConfig`](#interface-loadConfig) | function | ×2 | ×2 | Configuration from pi-host's environment. | `pi-host/src/supervisor/config.ts:34-49` |

<a id="interface-SupervisorConfig"></a>

**`SupervisorConfig`** · `pi-host/src/supervisor/config.ts:14-31` · type · ×2 files · ×2 uses

```ts
export type SupervisorConfig
```

<a id="interface-loadConfig"></a>

**`loadConfig`** · `pi-host/src/supervisor/config.ts:34-49` · function · ×2 files · ×2 uses

```ts
export function loadConfig(env: NodeJS.ProcessEnv = process.env): SupervisorConfig
```

Configuration from pi-host's environment.
