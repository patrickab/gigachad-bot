# `packages/harness-bridge/src/pi/service/server.ts`

Serves the Pi service's clients over a local socket and gives session code its shared basics.

It claims the state directory as its only service, accepts connections and dispatches method calls and event subscriptions. It holds no session logic: the session code registers its methods here and gets the event log, the writer lock and the stop hooks in return.

Consumes:
- Service modules that register their methods before clients are answered
- The event log and the writer locks, one of each per service
- Linux abstract unix sockets as the ownership lock of a state directory

Provides:
- One service per state directory, however many start at once: the others answer `already_running`
- The interface session code uses to add methods, append events, write session files, report being busy and clean up
- Replacement by a newer client, only while no part of the service reports being busy
- The fingerprint of the sources the service was started from, passed in by its starter, in the answer to a greeting

Invariants:
- The ownership lock is taken before the socket file is touched and given up after the stop callbacks ran and the connections closed, so an ending service never removes its successor's socket
- Session code writes session files inside the session writer lock offered here, except a model change sent to a session's live Pi process; a run Pi starts by itself is already writing when it takes the lock
- Frames that arrive early wait until every module is registered, so a client never sees a partial method set
- A method name can be registered only once

State:
- Registered methods, open connections and their subscriptions, in memory
- The ownership lock: an abstract socket named after the hash of the state directory's real path, freed by the kernel when the process dies

Facts:
- The lock is seen only within one network namespace; a service still listening on the socket file although the lock was free keeps the state directory
- A stop callback that never returns keeps the lock, so no other service can start until the process is ended
- Closing a server removes the socket file by path, whoever listens there now: checking the owner at the stop would not protect a successor
- While it stops, a greeting (`hello`) is refused `unavailable`, so the client looks for the next service
- The socket and a newly created state directory are private to the user, but the process umask is left alone because Pi writes the user's workspaces with it
- A socket file nobody listens on is taken over as a crashed service's
- An unexpected error in a method is logged here and reaches the client as unavailable
- Closing a connection ends its subscriptions, not the service

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/eventLog.ts`](eventLog.ts.md)
- [`packages/harness-bridge/src/pi/service/paths.ts`](paths.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](protocol.ts.md)
- [`packages/harness-bridge/src/pi/service/writerLock.ts`](writerLock.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](fork.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveProgress.ts`](liveProgress.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](main.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](models.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ServiceApi`](#interface-ServiceApi) | type | ×13 | ×16 | What session code gets inside the service. | `packages/harness-bridge/src/pi/service/server.ts:65-86` |
| [`ServiceLaunch`](#interface-ServiceLaunch) | type | ×2 | ×7 | How a client starts a service: its settings plus what tests add. | `packages/harness-bridge/src/pi/service/server.ts:52-60` |
| [`ServiceModule`](#interface-ServiceModule) | type | ×1 | ×3 |  | `packages/harness-bridge/src/pi/service/server.ts:88` |
| [`ServiceSettings`](#interface-ServiceSettings) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/server.ts:40-49` |
| [`MethodHandler`](#interface-MethodHandler) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/server.ts:62` |
| [`RunningService`](#interface-RunningService) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/server.ts:90-94` |
| [`runService`](#interface-runService) | function | ×0 | ×0 | Starts the service of `settings.stateDir`, or answers "already_running" when another one serves it. It reports… | `packages/harness-bridge/src/pi/service/server.ts:104-125` |

<a id="interface-ServiceApi"></a>

**`ServiceApi`** · `packages/harness-bridge/src/pi/service/server.ts:65-86` · type · ×13 files · ×16 uses

```ts
export type ServiceApi
```

What session code gets inside the service.

<a id="interface-ServiceLaunch"></a>

**`ServiceLaunch`** · `packages/harness-bridge/src/pi/service/server.ts:52-60` · type · ×2 files · ×7 uses

```ts
export type ServiceLaunch
```

How a client starts a service: its settings plus what tests add.

<a id="interface-ServiceModule"></a>

**`ServiceModule`** · `packages/harness-bridge/src/pi/service/server.ts:88` · type · ×1 files · ×3 uses

```ts
export type ServiceModule
```

<a id="interface-ServiceSettings"></a>

**`ServiceSettings`** · `packages/harness-bridge/src/pi/service/server.ts:40-49` · type · ×1 files · ×2 uses

```ts
export type ServiceSettings
```

<a id="interface-MethodHandler"></a>

**`MethodHandler`** · `packages/harness-bridge/src/pi/service/server.ts:62` · type · ×0 files · ×0 uses

```ts
export type MethodHandler<Input, Output>
```

<a id="interface-RunningService"></a>

**`RunningService`** · `packages/harness-bridge/src/pi/service/server.ts:90-94` · type · ×0 files · ×0 uses

```ts
export type RunningService
```

<a id="interface-runService"></a>

**`runService`** · `packages/harness-bridge/src/pi/service/server.ts:104-125` · function · ×0 files · ×0 uses

```ts
export async function runService(
  settings: ServiceSettings,
  modules: ServiceModule[],
  protocolVersion: number,
  sourceFingerprint?: string,
): Promise<RunningService | "already_running">
```

Starts the service of `settings.stateDir`, or answers "already_running" when another one serves it. It reports
`sourceFingerprint` to its clients.
