# `packages/harness-bridge/src/pi/service/sessionMethods.ts`

Assembles the Pi service's session features and registers the methods clients can call.

Each feature, such as forking or search, is one operation group: a module that names its methods and the abilities the harness gains from it. This file lists all groups, creates the state they share and answers the basic session methods itself.

Consumes:
- The operation groups beside it, and extra ones a launch names by path
- The session catalogue, opened once when the service starts and closed when it stops

Provides:
- The capabilities of the plain Pi harness, as the union of what its groups declare
- The list of served methods, by which a client notices that a running service is too old
- The shared context each group works with: service, sessions, turn control and models

Invariants:
- A new built-in group takes effect only once it is in the list here
- A group must register exactly the methods it names; anything else makes the registration throw
- The catalogue's close is registered after the sessions' and groups' stop callbacks, so it takes in what they still change

Facts:
- Extra groups count in what the service answers, but not in the capabilities the client derives from the built-in list
- Capabilities cross the socket as an array, because the protocol refuses sets
- A group may name no method and only declare a capability that other operations serve
- Groups register in list order, one after another; crash recovery runs during its group's registration
- Turn control is created before any group registers, so at a turn's end it starts the next held message before the groups' listeners hear of the end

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
- [`packages/harness-bridge/src/pi/service/protocol.ts`](protocol.ts.md)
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
- [`packages/harness-bridge/src/pi/service/usageMeters.ts`](usageMeters.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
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
- [`packages/harness-bridge/src/pi/service/usageMeters.ts`](usageMeters.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OperationGroup`](#interface-OperationGroup) | type | ×27 | ×27 |  | `packages/harness-bridge/src/pi/service/sessionMethods.ts:60-66` |
| [`GroupContext`](#interface-GroupContext) | type | ×1 | ×3 | What an operation group gets inside the service: the service and the state the groups share. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:53-58` |
| [`PI_BARE_CAPABILITIES`](#interface-PI_BARE_CAPABILITIES) | constant | ×1 | ×1 | The capabilities of `pi-bare` as the built-in operation groups declare them. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:99` |
| [`WireHarness`](#interface-WireHarness) | type | ×1 | ×1 | A harness as it crosses the wire: its capabilities as an array. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:102` |
| [`loadExtraModules`](#interface-loadExtraModules) | function | ×1 | ×1 | Loads extra modules by absolute path: a default export function is a service module, an object an operation group. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:114-123` |
| [`servedMethods`](#interface-servedMethods) | function | ×1 | ×1 | Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:108-111` |
| [`ExtraModules`](#interface-ExtraModules) | type | ×0 | ×0 | The service modules and operation groups of a launch's extra modules. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:105` |
| [`sessionMethods`](#interface-sessionMethods) | function | ×0 | ×0 | The service module of the sessions, with the built-in operation groups and `extraGroups`. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:126-152` |

<a id="interface-OperationGroup"></a>

**`OperationGroup`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:60-66` · type · ×27 files · ×27 uses

```ts
export type OperationGroup
```

<a id="interface-GroupContext"></a>

**`GroupContext`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:53-58` · type · ×1 files · ×3 uses

```ts
export type GroupContext
```

What an operation group gets inside the service: the service and the state the groups share.

<a id="interface-PI_BARE_CAPABILITIES"></a>

**`PI_BARE_CAPABILITIES`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:99` · constant · ×1 files · ×1 uses

```ts
export const PI_BARE_CAPABILITIES: readonly Capability[]
```

The capabilities of `pi-bare` as the built-in operation groups declare them.

<a id="interface-WireHarness"></a>

**`WireHarness`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:102` · type · ×1 files · ×1 uses

```ts
export type WireHarness
```

A harness as it crosses the wire: its capabilities as an array.

<a id="interface-loadExtraModules"></a>

**`loadExtraModules`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:114-123` · function · ×1 files · ×1 uses

```ts
export async function loadExtraModules(paths: readonly string[]): Promise<ExtraModules>
```

Loads extra modules by absolute path: a default export function is a service module, an object an operation group.

<a id="interface-servedMethods"></a>

**`servedMethods`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:108-111` · function · ×1 files · ×1 uses

```ts
export function servedMethods(extraGroups: readonly OperationGroup[] = []): string[]
```

Every method a service with the built-in groups and `extraGroups` answers, besides the core ones.

<a id="interface-ExtraModules"></a>

**`ExtraModules`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:105` · type · ×0 files · ×0 uses

```ts
export type ExtraModules
```

The service modules and operation groups of a launch's extra modules.

<a id="interface-sessionMethods"></a>

**`sessionMethods`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:126-152` · function · ×0 files · ×0 uses

```ts
export function sessionMethods(extraGroups: readonly OperationGroup[] = []): ServiceModule
```

The service module of the sessions, with the built-in operation groups and `extraGroups`.
