# `packages/harness-bridge/src/pi/service/server.ts`

The Pi service: one long-lived process per `stateDir` that answers its clients over a unix socket and owns the durable…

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
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](main.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](models.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ServiceApi`](#interface-ServiceApi) | type | ×10 | ×13 | What session code gets inside the service. | `packages/harness-bridge/src/pi/service/server.ts:58-72` |
| [`ServiceLaunch`](#interface-ServiceLaunch) | type | ×2 | ×5 | How a client starts a service: its settings plus what tests add. | `packages/harness-bridge/src/pi/service/server.ts:45-53` |
| [`ServiceModule`](#interface-ServiceModule) | type | ×1 | ×3 |  | `packages/harness-bridge/src/pi/service/server.ts:74` |
| [`ServiceSettings`](#interface-ServiceSettings) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/server.ts:35-42` |
| [`runService`](#interface-runService) | function | ×1 | ×1 | Starts the service of `settings.stateDir`, or answers "already_running" when another one serves it. | `packages/harness-bridge/src/pi/service/server.ts:87-102` |
| [`MethodHandler`](#interface-MethodHandler) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/server.ts:55` |
| [`RunningService`](#interface-RunningService) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/server.ts:76-80` |

<a id="interface-ServiceApi"></a>

**`ServiceApi`** · `packages/harness-bridge/src/pi/service/server.ts:58-72` · type · ×10 files · ×13 uses

```ts
export type ServiceApi
```

What session code gets inside the service.

<a id="interface-ServiceLaunch"></a>

**`ServiceLaunch`** · `packages/harness-bridge/src/pi/service/server.ts:45-53` · type · ×2 files · ×5 uses

```ts
export type ServiceLaunch
```

How a client starts a service: its settings plus what tests add.

<a id="interface-ServiceModule"></a>

**`ServiceModule`** · `packages/harness-bridge/src/pi/service/server.ts:74` · type · ×1 files · ×3 uses

```ts
export type ServiceModule
```

<a id="interface-ServiceSettings"></a>

**`ServiceSettings`** · `packages/harness-bridge/src/pi/service/server.ts:35-42` · type · ×1 files · ×2 uses

```ts
export type ServiceSettings
```

<a id="interface-runService"></a>

**`runService`** · `packages/harness-bridge/src/pi/service/server.ts:87-102` · function · ×1 files · ×1 uses

```ts
export async function runService(
  settings: ServiceSettings,
  modules: ServiceModule[],
  protocolVersion: number,
): Promise<RunningService | "already_running">
```

Starts the service of `settings.stateDir`, or answers "already_running" when another one serves it.

<a id="interface-MethodHandler"></a>

**`MethodHandler`** · `packages/harness-bridge/src/pi/service/server.ts:55` · type · ×0 files · ×0 uses

```ts
export type MethodHandler<Input, Output>
```

<a id="interface-RunningService"></a>

**`RunningService`** · `packages/harness-bridge/src/pi/service/server.ts:76-80` · type · ×0 files · ×0 uses

```ts
export type RunningService
```
