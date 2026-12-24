# `packages/harness-bridge/src/pi/service/paths.ts`

Names where the Pi service keeps its state, log and socket.

Consumes:
- The agent directory or the state directory chosen by the consumer

Provides:
- The same socket path for the same state directory in every process, which is how clients find the service
- The default state directory beside Pi's own sessions
- A check by path alone whether one path lies inside another

Facts:
- A socket path longer than 100 bytes, a limit set below those of Linux and macOS, is replaced by a hashed name in /tmp
- That directory is fixed instead of the system's temporary directory, because consumers can differ in that setting
- The inside check does not follow symlinks

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imported by

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ServicePaths`](#interface-ServicePaths) | type | ×2 | ×2 |  | `packages/harness-bridge/src/pi/service/paths.ts:17-26` |
| [`isInside`](#interface-isInside) | function | ×2 | ×3 | Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed). | `packages/harness-bridge/src/pi/service/paths.ts:45-49` |
| [`servicePaths`](#interface-servicePaths) | function | ×2 | ×5 |  | `packages/harness-bridge/src/pi/service/paths.ts:33-42` |
| [`defaultStateDir`](#interface-defaultStateDir) | function | ×1 | ×1 | The state dir a Pi service uses for `agentDir` when the consumer names none. | `packages/harness-bridge/src/pi/service/paths.ts:29-31` |

<a id="interface-ServicePaths"></a>

**`ServicePaths`** · `packages/harness-bridge/src/pi/service/paths.ts:17-26` · type · ×2 files · ×2 uses

```ts
export type ServicePaths
```

<a id="interface-isInside"></a>

**`isInside`** · `packages/harness-bridge/src/pi/service/paths.ts:45-49` · function · ×2 files · ×3 uses

```ts
export function isInside(path: string, directory: string): boolean
```

Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed).

<a id="interface-servicePaths"></a>

**`servicePaths`** · `packages/harness-bridge/src/pi/service/paths.ts:33-42` · function · ×2 files · ×5 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```

<a id="interface-defaultStateDir"></a>

**`defaultStateDir`** · `packages/harness-bridge/src/pi/service/paths.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function defaultStateDir(agentDir: string): string
```

The state dir a Pi service uses for `agentDir` when the consumer names none.
