# `packages/harness-bridge/src/pi/client.ts`

The client side of the Pi service: reaches the service of a `stateDir` (starting it detached when none runs), calls its…

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/service/eventLog.ts`](service/eventLog.ts.md)
- [`packages/harness-bridge/src/pi/service/paths.ts`](service/paths.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](service/protocol.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](service/server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/pi/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](runHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ServiceClient`](#interface-ServiceClient) | class | ×2 | ×4 | A client's connection to the service of its state dir, moved to a newer service once the older one is idle. | `packages/harness-bridge/src/pi/client.ts:59-118` |
| [`connectService`](#interface-connectService) | function | ×1 | ×1 | Connects to the service of `launch.stateDir`, starting it or replacing an older idle one as needed. | `packages/harness-bridge/src/pi/client.ts:49-53` |
| [`ServiceConnection`](#interface-ServiceConnection) | class | ×0 | ×0 | One connection to a running service. | `packages/harness-bridge/src/pi/client.ts:167-308` |
| [`stopService`](#interface-stopService) | function | ×0 | ×0 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. | `packages/harness-bridge/src/pi/client.ts:153-164` |

<a id="interface-ServiceClient"></a>

**`ServiceClient`** · `packages/harness-bridge/src/pi/client.ts:59-118` · class · ×2 files · ×4 uses

```ts
export class ServiceClient
```

A client's connection to the service of its state dir, moved to a newer service once the older one is idle.

<a id="interface-connectService"></a>

**`connectService`** · `packages/harness-bridge/src/pi/client.ts:49-53` · function · ×1 files · ×1 uses

```ts
export async function connectService(launch: ServiceLaunch): Promise<ServiceClient>
```

Connects to the service of `launch.stateDir`, starting it or replacing an older idle one as needed.

<a id="interface-ServiceConnection"></a>

**`ServiceConnection`** · `packages/harness-bridge/src/pi/client.ts:167-308` · class · ×0 files · ×0 uses

```ts
export class ServiceConnection
```

One connection to a running service.

<a id="interface-stopService"></a>

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:153-164` · function · ×0 files · ×0 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
