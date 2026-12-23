# `packages/harness-bridge/src/pi/client.ts`

Client of the Pi service over a unix socket; starts the service detached when none runs.

Consumes:
- service/main.ts, service/paths.ts, service/protocol.ts

Provides:
- connectService, stopService, ServiceClient, ServiceConnection

Invariants:
- A service serving another agent dir is refused invalid_input
- An older idle service is replaced; a busy one is used as is
- The started service keeps the environment and piCommand of its starter for its life
- A start settles only once its spawned process serves or has ended: a start-race loser still booting would otherwise take the socket over after the winner stops

Facts:
- startService spawns `bun service/main.ts <launch JSON>` with process.execPath, cwd = the state dir, detached, stdout/stderr to <stateDir>/service.log, and the caller's whole process.env
- There is no connect-only mode: a refused socket (ENOENT/ECONNREFUSED) always starts a service
- ServiceClient reconnects (and can start again) on a closed connection
- stopService does not see a service that is still starting: callers settle their pending connectService first

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/service/eventLog.ts`](service/eventLog.ts.md)
- [`packages/harness-bridge/src/pi/service/paths.ts`](service/paths.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](service/protocol.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](service/server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)

## Imported by

- [`packages/agent-factory/src/task/core-test-kit.ts`](../../../agent-factory/src/task/core-test-kit.ts.md)
- [`packages/harness-bridge/src/pi/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/pi/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](runHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ServiceClient`](#interface-ServiceClient) | class | ×2 | ×4 | A client's connection to the service of its state dir, moved to a newer service once the older one is idle. | `packages/harness-bridge/src/pi/client.ts:61-120` |
| [`connectService`](#interface-connectService) | function | ×1 | ×1 | Connects to the service of `launch.stateDir`, starting it or replacing an older idle one as needed. | `packages/harness-bridge/src/pi/client.ts:51-55` |
| [`stopService`](#interface-stopService) | function | ×1 | ×1 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. | `packages/harness-bridge/src/pi/client.ts:155-166` |
| [`ServiceConnection`](#interface-ServiceConnection) | class | ×0 | ×0 | One connection to a running service. | `packages/harness-bridge/src/pi/client.ts:169-310` |

<a id="interface-ServiceClient"></a>

**`ServiceClient`** · `packages/harness-bridge/src/pi/client.ts:61-120` · class · ×2 files · ×4 uses

```ts
export class ServiceClient
```

A client's connection to the service of its state dir, moved to a newer service once the older one is idle.

<a id="interface-connectService"></a>

**`connectService`** · `packages/harness-bridge/src/pi/client.ts:51-55` · function · ×1 files · ×1 uses

```ts
export async function connectService(launch: ServiceLaunch): Promise<ServiceClient>
```

Connects to the service of `launch.stateDir`, starting it or replacing an older idle one as needed.

<a id="interface-stopService"></a>

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:155-166` · function · ×1 files · ×1 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.

<a id="interface-ServiceConnection"></a>

**`ServiceConnection`** · `packages/harness-bridge/src/pi/client.ts:169-310` · class · ×0 files · ×0 uses

```ts
export class ServiceConnection
```

One connection to a running service.
