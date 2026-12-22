# `src/pi/client.ts`

Client side of the Pi service: finds or starts the detached service of a stateDir and speaks its socket protocol.

One unix-socket connection per engine; calls are request/response by id, `events` opens one subscription per iteration. A client meeting an older idle service replaces it (service.replace), a busy one is used as is. Without a cursor `events` subscribes at the call (so 'from now' is the call's now), and that subscription stays open on the service until iterated and ended or the connection closes.

Consumes:
- service/protocol.ts frames and core methods
- service/paths.ts socket path
- service/main.ts (spawned with process.execPath, detached, stdout/stderr to service.log, cwd stateDir)
- sessionMethods.servedMethods and loadExtraModules

Provides:
- connectService, ServiceClient (call, events, close), ServiceConnection, stopService

Invariants:
- The spawned service outlives the client (detached, unref) and keeps the starting client's environment and piCommand
- A lost connection rejects calls and open iterations `unavailable`; close() ends iterations as done
- A service serving another agent dir is refused invalid_input

Facts:
- Start timeout 15 s, exit timeout 15 s, poll 25 ms (client.ts:42-44)
- Uses Bun.sleep: the client side runs under Bun

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/pi/service/eventLog.ts`](service/eventLog.ts.md)
- [`src/pi/service/paths.ts`](service/paths.ts.md)
- [`src/pi/service/protocol.ts`](service/protocol.ts.md)
- [`src/pi/service/server.ts`](service/server.ts.md)
- [`src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)

## Imported by

- [`src/pi/engine.ts`](engine.ts.md)
- [`src/pi/index.ts`](index.ts.md)
- [`src/pi/runHooks.ts`](runHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ServiceClient`](#interface-ServiceClient) | class | ×2 | ×4 | A client's connection to the service of its state dir, moved to a newer service once the older one is idle. | `src/pi/client.ts:59-118` |
| [`connectService`](#interface-connectService) | function | ×1 | ×1 | Connects to the service of `launch.stateDir`, starting it or replacing an older idle one as needed. | `src/pi/client.ts:49-53` |
| [`ServiceConnection`](#interface-ServiceConnection) | class | ×0 | ×0 | One connection to a running service. | `src/pi/client.ts:167-308` |
| [`stopService`](#interface-stopService) | function | ×0 | ×0 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. | `src/pi/client.ts:153-164` |

<a id="interface-ServiceClient"></a>

**`ServiceClient`** · `src/pi/client.ts:59-118` · class · ×2 files · ×4 uses

```ts
export class ServiceClient
```

A client's connection to the service of its state dir, moved to a newer service once the older one is idle.

<a id="interface-connectService"></a>

**`connectService`** · `src/pi/client.ts:49-53` · function · ×1 files · ×1 uses

```ts
export async function connectService(launch: ServiceLaunch): Promise<ServiceClient>
```

Connects to the service of `launch.stateDir`, starting it or replacing an older idle one as needed.

<a id="interface-ServiceConnection"></a>

**`ServiceConnection`** · `src/pi/client.ts:167-308` · class · ×0 files · ×0 uses

```ts
export class ServiceConnection
```

One connection to a running service.

<a id="interface-stopService"></a>

**`stopService`** · `src/pi/client.ts:153-164` · function · ×0 files · ×0 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
