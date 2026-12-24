# `packages/harness-bridge/src/pi/client.ts`

Client of the background Pi service: connects by unix socket, starts or replaces the service, calls it, reads events.

Pi sessions run in a long-lived service process per state dir, so they outlive the program that started them. Every engine connection goes through this client, which starts the service when none runs and, when it connects or calls a method the service lacks, swaps an outdated idle one for a new one. A client can also be told to use only a service that another process starts.

Consumes:
- The service's frame protocol, socket path and entry script
- The list of methods a current service must answer, including those of extra operation groups named in the launch

Provides:
- Method calls whose failures arrive as the service's own `EngineError`
- Event streams that can be resumed from a cursor
- Stopping the service of a state dir and waiting until its process is gone

Invariants:
- A service counts as older when its protocol version is lower or it lacks a method this client serves
- A busy older service is used as it is; calls to a method it lacks reject `outdated` until it runs no turn
- A client with `runningServiceOnly` starts and replaces no service, also at a reconnect: it waits for one, then fails `unavailable`, and uses an older one as it is
- A service serving another agent dir is refused `invalid_input`
- A start settles only once the spawned process serves, is gone or is still alive 15 s after its SIGTERM; settling earlier would let a start race loser take over the socket later
- An iteration its consumer left is done at once and drops the events that had already arrived; one that ends otherwise yields them first

State:
- One socket connection with its pending calls and open event iterations; one refresh attempt at a time shared by waiting calls

Facts:
- A service lives in the cgroup of the process that started it, so a process that must not own it has to connect with `runningServiceOnly`
- With `runningServiceOnly`, a method the older service lacks stays `outdated` until another process replaces that service
- Closing the connection from this side ends every open event iteration as done, a lost connection rejects them `unavailable`: a consumer sharing the connection cannot tell the first from a regular end
- A busy service with only a lower protocol version, and no missing method, is called without any error or log line, also where a method changed shape
- A service with a higher protocol version is accepted as long as it has every method this client serves
- Method calls reconnect a closed connection, unless this client was closed; events use the current one and fail `unavailable`
- Replacing a service ends open event iterations `unavailable`; the consumer resumes them from its cursor
- Events without a cursor subscribe at the call, not at the first read; an unread subscription stays open on the service until ended or the connection closes
- Events wait in an unbounded queue until the consumer reads them
- A frame that is no JSON closes the connection, with the same effect as losing it
- A started service keeps the environment and Pi command of the client that started it
- The service's output goes to `service.log` in the state dir; an error for a service that failed to start or to listen in time names that file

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
| [`ServiceClient`](#interface-ServiceClient) | class | ×2 | ×4 | A client's connection to the service of its state dir, moved to a newer service once the older one is idle. | `packages/harness-bridge/src/pi/client.ts:82-141` |
| [`RunningServiceOnly`](#interface-RunningServiceOnly) | type | ×1 | ×1 | For a client that only uses a service another client starts: how long it waits for one while none runs. | `packages/harness-bridge/src/pi/client.ts:56` |
| [`connectService`](#interface-connectService) | function | ×1 | ×1 | Connects to the service of `launch.stateDir`, starting it or replacing an older idle one as needed; neither with… | `packages/harness-bridge/src/pi/client.ts:62-69` |
| [`stopService`](#interface-stopService) | function | ×1 | ×1 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. | `packages/harness-bridge/src/pi/client.ts:181-192` |
| [`ServiceConnection`](#interface-ServiceConnection) | class | ×0 | ×0 | One connection to a running service. | `packages/harness-bridge/src/pi/client.ts:195-336` |

<a id="interface-ServiceClient"></a>

**`ServiceClient`** · `packages/harness-bridge/src/pi/client.ts:82-141` · class · ×2 files · ×4 uses

```ts
export class ServiceClient
```

A client's connection to the service of its state dir, moved to a newer service once the older one is idle.

<a id="interface-RunningServiceOnly"></a>

**`RunningServiceOnly`** · `packages/harness-bridge/src/pi/client.ts:56` · type · ×1 files · ×1 uses

```ts
export type RunningServiceOnly
```

For a client that only uses a service another client starts: how long it waits for one while none runs.

<a id="interface-connectService"></a>

**`connectService`** · `packages/harness-bridge/src/pi/client.ts:62-69` · function · ×1 files · ×1 uses

```ts
export async function connectService(
  launch: ServiceLaunch,
  runningServiceOnly?: RunningServiceOnly,
): Promise<ServiceClient>
```

Connects to the service of `launch.stateDir`, starting it or replacing an older idle one as needed; neither with
`runningServiceOnly`.

<a id="interface-stopService"></a>

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:181-192` · function · ×1 files · ×1 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.

<a id="interface-ServiceConnection"></a>

**`ServiceConnection`** · `packages/harness-bridge/src/pi/client.ts:195-336` · class · ×0 files · ×0 uses

```ts
export class ServiceConnection
```

One connection to a running service.
