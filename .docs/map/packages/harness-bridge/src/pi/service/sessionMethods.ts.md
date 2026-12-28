# `packages/harness-bridge/src/pi/service/sessionMethods.ts`

Assembles the Pi service's session features and registers the methods clients can call.

Each feature, such as forking or search, is one operation group: a module with the handlers for the methods and abilities that `wire/operations.ts` declares for it. This file lists all groups, creates the state they share and answers the basic session methods itself.

Consumes:
- The operation groups beside it, and the extra ones the service's entry loaded for the launch
- The session catalogue, opened once when the service starts and closed when it stops
- The declaration of the operations, shared with the client

Provides:
- The harness as clients see it, with the declared capabilities of the built-in and extra groups
- The shared context each group works with: service, sessions, turn control and models

Invariants:
- Every declared group with methods is listed here, or it is a type error; a group without methods is listed only when it does something in the service
- A group must register exactly the methods it declares; anything else makes the registration throw
- The catalogue's close is registered after the sessions' and groups' stop callbacks, so it takes in what they still change

Facts:
- The models are asked for as the service starts, without waiting: the first created session would otherwise wait for a whole Pi start
- Extra groups count in what the service answers, but not in the capabilities the client derives from the built-in list
- Capabilities cross the socket as an array, because the protocol refuses sets
- A group may declare no method, only a capability that other operations serve
- Groups register in list order, one after another; crash recovery runs during its group's registration
- Turn control is created before any group registers, so at a turn's end it starts the next held message before the groups' listeners hear of the end
- Trap: `liveProgress` has a module but no method, so leaving it out of the list is no type error
- A failure to load the models at the start is logged; a service stopped while still loading them may log that line, which is harmless

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/definition.ts`](../definition.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](../launch.ts.md)
- [`packages/harness-bridge/src/pi/service/btw.ts`](btw.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/pi/service/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](fork.ts.md)
- [`packages/harness-bridge/src/pi/service/images.ts`](images.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveProgress.ts`](liveProgress.ts.md)
- [`packages/harness-bridge/src/pi/service/marks.ts`](marks.ts.md)
- [`packages/harness-bridge/src/pi/service/modelRequests.ts`](modelRequests.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](models.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/rename.ts`](rename.ts.md)
- [`packages/harness-bridge/src/pi/service/resourceUsage.ts`](resourceUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](search.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](setAgent.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/structuredOutput.ts`](structuredOutput.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolLimit.ts`](toolLimit.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/service/visibility.ts`](visibility.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/extraModules.ts`](../extraModules.ts.md)
- [`packages/harness-bridge/src/pi/service/btw.ts`](btw.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/pi/service/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](fork.ts.md)
- [`packages/harness-bridge/src/pi/service/images.ts`](images.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveProgress.ts`](liveProgress.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](main.ts.md)
- [`packages/harness-bridge/src/pi/service/marks.ts`](marks.ts.md)
- [`packages/harness-bridge/src/pi/service/modelRequests.ts`](modelRequests.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/rename.ts`](rename.ts.md)
- [`packages/harness-bridge/src/pi/service/resourceUsage.ts`](resourceUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](setAgent.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/structuredOutput.ts`](structuredOutput.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolLimit.ts`](toolLimit.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/service/visibility.ts`](visibility.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OperationGroup`](#interface-OperationGroup) | type | ×28 | ×30 |  | `packages/harness-bridge/src/pi/service/sessionMethods.ts:54-57` |
| [`GroupContext`](#interface-GroupContext) | type | ×1 | ×3 | What an operation group gets inside the service: the service and the state the groups share. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:47-52` |
| [`sessionMethods`](#interface-sessionMethods) | function | ×0 | ×0 | The service module of the sessions, with the built-in operation groups and `extraGroups`. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:90-116` |

<a id="interface-OperationGroup"></a>

**`OperationGroup`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:54-57` · type · ×28 files · ×30 uses

```ts
export type OperationGroup
```

<a id="interface-GroupContext"></a>

**`GroupContext`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:47-52` · type · ×1 files · ×3 uses

```ts
export type GroupContext
```

What an operation group gets inside the service: the service and the state the groups share.

<a id="interface-sessionMethods"></a>

**`sessionMethods`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:90-116` · function · ×0 files · ×0 uses

```ts
export function sessionMethods(extraGroups: readonly OperationGroup[] = []): ServiceModule
```

The service module of the sessions, with the built-in operation groups and `extraGroups`.
