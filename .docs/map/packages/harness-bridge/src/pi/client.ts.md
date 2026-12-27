# `packages/harness-bridge/src/pi/client.ts`

Client of the background Pi service: connects by unix socket, starts or replaces the service, calls it, reads events.

Pi sessions run in a long-lived service process per state dir, so they outlive the program that started them, unless it asked for a service of its own, which runs in its process group. Every engine connection goes through this client, which starts the service when none runs and, when it connects or calls a method the service lacks, swaps an outdated idle one for a new one. A client can also be told to use only a service that another process starts.

Consumes:
- The service's frame protocol, socket path and entry script
- Exit code 0 of a spawned service as the sign that another one still owns the state dir
- The list of methods a current service must answer, including those of extra operation groups named in the launch
- The fingerprint of the sources on disk, when `replaceOutdatedSources` is set: at the process's first such connect and whenever a service's fingerprint differs

Provides:
- Method calls whose failures arrive as the service's own `EngineError`
- Event streams that can be resumed from a cursor
- A closed connection reopened by the next call or event subscription, so a consumer can keep one client across service restarts
- Stopping the service of a state dir and waiting until its process is gone
- Method calls that carry the caller's current performance trace, so the service records its work under it

Invariants:
- Without `replaceOutdatedSources` a service counts as older when its protocol version is lower or it lacks a method this client serves
- A busy older service is used as it is; calls to a method it lacks reject `outdated` until it runs no turn
- A client with `runningServiceOnly` starts and replaces no service, also at a reconnect: it waits for one, then fails `unavailable`, and uses an older one as it is
- A service serving another agent dir or sessions dir is refused `invalid_input`
- A start settles only once the spawned process serves, is gone or is still alive 15 s after its SIGTERM; settling earlier would let a start race loser take over the socket later
- A spawned service that gave way while none can be reached is followed by another, until one serves or 15 s have passed since the first
- An iteration its consumer left is done at once and drops the events that had already arrived; one that ends otherwise yields them first
- On an open connection, events without a cursor subscribe at the call, not at the first read, so none between the two are missed
- With `replaceOutdatedSources` a service counts as older when its source fingerprint is missing or differs from this process's own, whatever its version and methods, and only while the sources on disk are still this process's
- A process whose own sources changed on disk replaces nothing with that option, but starts a service when none runs; this also rules out a replacement at every connect

State:
- One socket connection with its pending calls and open event iterations; one refresh attempt at a time shared by waiting calls and subscriptions
- This process's own source fingerprint per list of extra modules, for the life of the process

Facts:
- A connection reset while connecting, or closed before the greeting is answered, means the service is stopping: it counts as no service, not as an error
- A replace request whose connection closes unanswered counts as granted: another client's request stopped that service
- Stopping does not wait for a service whose shutdown has already closed its socket, since its process id is not known then
- A service lives in the cgroup of the process that started it, so a process that must not own it has to connect with `runningServiceOnly`
- With `runningServiceOnly`, a method the older service lacks stays `outdated` until another process replaces that service
- Closing the connection from this side ends every open event iteration as done, a lost connection rejects them `unavailable`: a consumer sharing the connection cannot tell the first from a regular end
- A busy service with only a lower protocol version, and no missing method, is called without any error or log line, also where a method changed shape
- A service with a higher protocol version is accepted as long as it has every method this client serves
- Method calls and event subscriptions reconnect a closed connection, unless this client was closed
- A subscription on a closed connection is made once the service is reached: without a cursor, events before that are not delivered
- Open event iterations are never moved to a new connection: a lost or replaced service ends them `unavailable`, and the consumer resumes from its cursor
- An unread subscription stays open on the service until ended or the connection closes
- Events wait in an unbounded queue until the consumer reads them
- A frame that is no JSON closes the connection, with the same effect as losing it
- A started service keeps the environment and Pi command of the client that started it, with the environment `ownService` adds
- The service's output goes to `service.log` in the state dir; an error for a service that failed to start or to listen in time names that file
- Clients of different checkouts that both set `replaceOutdatedSources` replace each other's idle service in turns
- The own fingerprint is taken at the first connect with `replaceOutdatedSources`, not when the module loads: a process that first connects long after its start can take newer sources for its own

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/extraModules.ts`](extraModules.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](wire/operations.ts.md)
- [`packages/harness-bridge/src/pi/wire/paths.ts`](wire/paths.ts.md)
- [`packages/harness-bridge/src/pi/wire/protocol.ts`](wire/protocol.ts.md)
- [`packages/harness-bridge/src/pi/wire/serviceLaunch.ts`](wire/serviceLaunch.ts.md)
- [`packages/harness-bridge/src/pi/wire/sourceFingerprint.ts`](wire/sourceFingerprint.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-follow.ts`](../../../agent-factory/scripts/measure-follow.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](../../../agent-factory/src/base/base-test-kit.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../../../agent-factory/src/scenarios/scenario-kit.ts.md)
- [`packages/harness-bridge/src/pi/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/pi/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](runHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stopService`](#interface-stopService) | function | ×3 | ×3 | Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs. A service that is… | `packages/harness-bridge/src/pi/client.ts:271-282` |
| [`ServiceClient`](#interface-ServiceClient) | class | ×2 | ×4 | A client's connection to the service of its state dir, moved to a newer service once the older one is idle. | `packages/harness-bridge/src/pi/client.ts:121-186` |
| [`OwnService`](#interface-OwnService) | type | ×1 | ×1 | For a client whose service is its own: one it starts runs in this process's group, so it ends with that group, and gets… | `packages/harness-bridge/src/pi/client.ts:82` |
| [`RunningServiceOnly`](#interface-RunningServiceOnly) | type | ×1 | ×1 | For a client that only uses a service another client starts: how long it waits for one while none runs. | `packages/harness-bridge/src/pi/client.ts:76` |
| [`connectService`](#interface-connectService) | function | ×1 | ×1 | Connects to the service of `launch.stateDir`, starting it or replacing an older idle one as needed; neither with… | `packages/harness-bridge/src/pi/client.ts:89-105` |
| [`ServiceConnection`](#interface-ServiceConnection) | class | ×0 | ×0 | One connection to a running service. | `packages/harness-bridge/src/pi/client.ts:305-449` |

<a id="interface-stopService"></a>

**`stopService`** · `packages/harness-bridge/src/pi/client.ts:271-282` · function · ×3 files · ×3 uses

```ts
export async function stopService(stateDir: string): Promise<void>
```

Stops the service of `stateDir` and waits until its process is gone; does nothing when none runs.
A service that is already stopping is not waited for: its process may still use `stateDir` afterwards.

<a id="interface-ServiceClient"></a>

**`ServiceClient`** · `packages/harness-bridge/src/pi/client.ts:121-186` · class · ×2 files · ×4 uses

```ts
export class ServiceClient
```

A client's connection to the service of its state dir, moved to a newer service once the older one is idle.

<a id="interface-OwnService"></a>

**`OwnService`** · `packages/harness-bridge/src/pi/client.ts:82` · type · ×1 files · ×1 uses

```ts
export type OwnService
```

For a client whose service is its own: one it starts runs in this process's group, so it ends with that group, and
gets `environment` on top of this process's.

<a id="interface-RunningServiceOnly"></a>

**`RunningServiceOnly`** · `packages/harness-bridge/src/pi/client.ts:76` · type · ×1 files · ×1 uses

```ts
export type RunningServiceOnly
```

For a client that only uses a service another client starts: how long it waits for one while none runs.

<a id="interface-connectService"></a>

**`connectService`** · `packages/harness-bridge/src/pi/client.ts:89-105` · function · ×1 files · ×1 uses

```ts
export async function connectService(
  launch: ServiceLaunch,
  runningServiceOnly?: RunningServiceOnly,
  replaceOutdatedSources = false,
  ownService?: OwnService,
): Promise<ServiceClient>
```

Connects to the service of `launch.stateDir`, starting it or replacing an older idle one as needed; neither with
`runningServiceOnly`. With `replaceOutdatedSources` a service started from other sources than this process counts as
older, as long as the sources on disk are still this process's.

<a id="interface-ServiceConnection"></a>

**`ServiceConnection`** · `packages/harness-bridge/src/pi/client.ts:305-449` · class · ×0 files · ×0 uses

```ts
export class ServiceConnection
```

One connection to a running service.
