# `src/pi/service/server.ts`

The long-lived service: unix-socket server with core methods, event-log subscriptions and the per-session writer locks.

One service per stateDir. The socket is the service's lock: a live listener makes a new service give way, a stale socket file is removed and taken over. Handlers are registered by service modules through ServiceApi; frames wait until every module is registered.

Consumes:
- EventLog (eventLog.ts)
- SessionWriterLocks (writerLock.ts)
- servicePaths (paths.ts)
- protocol.ts frames

Provides:
- runService, ServiceApi (registerMethod, appendEvent, withSessionWriter, addBusyCheck, onStop), ServiceLaunch, ServiceSettings

Invariants:
- Socket mode 0600, state dir 0700
- A method's EngineError reaches the client whole; any other failure is logged and answered `unavailable`
- Closing a connection ends its event subscriptions; the service keeps running
- service.replace stops the service only when no busy check says a turn runs
- ServiceLaunch.extraModules and protocolVersion are test-only knobs

State:
- methods, connections, subscriptions in memory; durable state is in EventLog and the lock record

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/service/eventLog.ts`](eventLog.ts.md)
- [`src/pi/service/paths.ts`](paths.ts.md)
- [`src/pi/service/protocol.ts`](protocol.ts.md)
- [`src/pi/service/writerLock.ts`](writerLock.ts.md)

## Imported by

- [`src/pi/client.ts`](../client.ts.md)
- [`src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`src/pi/service/fork.ts`](fork.ts.md)
- [`src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/main.ts`](main.ts.md)
- [`src/pi/service/models.ts`](models.ts.md)
- [`src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`src/pi/service/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ServiceApi`](#interface-ServiceApi) | type | ×9 | ×12 | What session code gets inside the service. | `src/pi/service/server.ts:58-72` |
| [`ServiceLaunch`](#interface-ServiceLaunch) | type | ×2 | ×5 | How a client starts a service: its settings plus what tests add. | `src/pi/service/server.ts:45-53` |
| [`ServiceModule`](#interface-ServiceModule) | type | ×1 | ×3 |  | `src/pi/service/server.ts:74` |
| [`ServiceSettings`](#interface-ServiceSettings) | type | ×1 | ×2 |  | `src/pi/service/server.ts:35-42` |
| [`runService`](#interface-runService) | function | ×1 | ×1 | Starts the service of `settings.stateDir`, or answers "already_running" when another one serves it. | `src/pi/service/server.ts:87-102` |
| [`MethodHandler`](#interface-MethodHandler) | type | ×0 | ×0 |  | `src/pi/service/server.ts:55` |
| [`RunningService`](#interface-RunningService) | type | ×0 | ×0 |  | `src/pi/service/server.ts:76-80` |

<a id="interface-ServiceApi"></a>

**`ServiceApi`** · `src/pi/service/server.ts:58-72` · type · ×9 files · ×12 uses

```ts
export type ServiceApi
```

What session code gets inside the service.

<a id="interface-ServiceLaunch"></a>

**`ServiceLaunch`** · `src/pi/service/server.ts:45-53` · type · ×2 files · ×5 uses

```ts
export type ServiceLaunch
```

How a client starts a service: its settings plus what tests add.

<a id="interface-ServiceModule"></a>

**`ServiceModule`** · `src/pi/service/server.ts:74` · type · ×1 files · ×3 uses

```ts
export type ServiceModule
```

<a id="interface-ServiceSettings"></a>

**`ServiceSettings`** · `src/pi/service/server.ts:35-42` · type · ×1 files · ×2 uses

```ts
export type ServiceSettings
```

<a id="interface-runService"></a>

**`runService`** · `src/pi/service/server.ts:87-102` · function · ×1 files · ×1 uses

```ts
export async function runService(
  settings: ServiceSettings,
  modules: ServiceModule[],
  protocolVersion: number,
): Promise<RunningService | "already_running">
```

Starts the service of `settings.stateDir`, or answers "already_running" when another one serves it.

<a id="interface-MethodHandler"></a>

**`MethodHandler`** · `src/pi/service/server.ts:55` · type · ×0 files · ×0 uses

```ts
export type MethodHandler<Input, Output>
```

<a id="interface-RunningService"></a>

**`RunningService`** · `src/pi/service/server.ts:76-80` · type · ×0 files · ×0 uses

```ts
export type RunningService
```
