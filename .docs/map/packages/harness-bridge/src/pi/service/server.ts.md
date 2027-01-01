# `packages/harness-bridge/src/pi/service/server.ts`

Serves the Pi service's clients over a local socket and gives session code its shared basics.

It claims the state directory as its only service, accepts connections and dispatches method calls and event subscriptions. It holds no session logic: the session code registers its methods here and gets the event log, the writer lock and the stop hooks in return.

Consumes:
- Service modules that register their methods before clients are answered
- The event log and the writer locks, one of each per service
- Linux abstract unix sockets as the ownership lock of a state directory

Provides:
- One service per state directory, however many start at once: the others answer `already_running`
- The interface session code uses to add methods, append and publish events, write session files, ask whether a Pi outside the service holds one, report being busy and clean up
- An appended event is delivered at once and stored in the background; the appender is told whether it was stored
- Replacement by a newer client, only while no busy check reports being busy
- The fingerprint of the sources the service was started from, passed in by its starter, in the answer to a greeting
- A performance record per call of a known method, under the caller's trace, except for methods that only wait for a turn or an ask: `refused` for an engine error other than `unavailable`, `cancelled` when the caller's connection closed first

Invariants:
- The ownership lock is taken before the socket file is touched and given up after the stop callbacks ran, the connections closed and the event log's writes ended, so an ending service does not remove its successor's socket
- Session code writes session files inside the session writer lock offered here, except a model change sent to a session's live Pi process; a run Pi starts by itself is already writing when it takes the lock
- Frames that arrive early wait until every module is registered, so a client never sees a partial method set
- A method name can be registered only once
- A method that only waits has to be listed as such, else its waiting is recorded as the service's own time; one that waits for a model belongs into the list of model methods

State:
- Registered methods, open connections and their subscriptions, in memory
- The ownership lock: an abstract socket named after the hash of the state directory's real path, freed by the kernel when the process dies

Facts:
- A service still listening on the socket file although the lock was free, such as one in another network namespace, keeps the state directory
- A stop callback that never returns, or an event write the disk never answers, keeps the lock, so no other service can start until the process is ended
- While it stops, a greeting (`hello`) is refused `unavailable`, so the client looks for the next service
- The socket and a newly created state directory are private to the user, but the process umask is left alone because Pi writes the user's workspaces with it
- A socket file nobody listens on is taken over as a crashed service's
- An unexpected error in a method is logged here and reaches the client as `unavailable`
- Closing a connection ends its subscriptions, not the service

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/eventLog.ts`](eventLog.ts.md)
- [`packages/harness-bridge/src/pi/service/writerLock.ts`](writerLock.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)
- [`packages/harness-bridge/src/pi/wire/paths.ts`](../wire/paths.ts.md)
- [`packages/harness-bridge/src/pi/wire/protocol.ts`](../wire/protocol.ts.md)
- [`packages/harness-bridge/src/pi/wire/serviceLaunch.ts`](../wire/serviceLaunch.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/extraModules.ts`](../extraModules.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](fork.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveProgress.ts`](liveProgress.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](main.ts.md)
- [`packages/harness-bridge/src/pi/service/marks.ts`](marks.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](setAgent.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/service/waitingAsks.ts`](waitingAsks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ServiceApi`](#interface-ServiceApi) | type | ×16 | ×20 | What session code gets inside the service. | `packages/harness-bridge/src/pi/service/server.ts:30-66` |
| [`ServiceModule`](#interface-ServiceModule) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/service/server.ts:68` |
| [`MethodHandler`](#interface-MethodHandler) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/server.ts:27` |
| [`RunningService`](#interface-RunningService) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/server.ts:70-74` |
| [`runService`](#interface-runService) | function | ×0 | ×0 | Starts the service of `settings.stateDir`; "already_running" when another one still owns it. | `packages/harness-bridge/src/pi/service/server.ts:89-111` |

<a id="interface-ServiceApi"></a>

**`ServiceApi`** · `packages/harness-bridge/src/pi/service/server.ts:30-66` · type · ×16 files · ×20 uses

```ts
export type ServiceApi
```

What session code gets inside the service.

<a id="interface-ServiceModule"></a>

**`ServiceModule`** · `packages/harness-bridge/src/pi/service/server.ts:68` · type · ×2 files · ×3 uses

```ts
export type ServiceModule
```

<a id="interface-MethodHandler"></a>

**`MethodHandler`** · `packages/harness-bridge/src/pi/service/server.ts:27` · type · ×0 files · ×0 uses

```ts
export type MethodHandler<Input, Output>
```

<a id="interface-RunningService"></a>

**`RunningService`** · `packages/harness-bridge/src/pi/service/server.ts:70-74` · type · ×0 files · ×0 uses

```ts
export type RunningService
```

<a id="interface-runService"></a>

**`runService`** · `packages/harness-bridge/src/pi/service/server.ts:89-111` · function · ×0 files · ×0 uses

```ts
export async function runService(
  settings: ServiceSettings,
  modules: ServiceModule[],
  protocolVersion: number,
  sourceFingerprint?: string,
): Promise<RunningService | "already_running">
```

Starts the service of `settings.stateDir`; "already_running" when another one still owns it.
