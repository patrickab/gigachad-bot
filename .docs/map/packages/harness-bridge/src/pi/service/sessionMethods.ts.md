# `packages/harness-bridge/src/pi/service/sessionMethods.ts`

The service module of the Pi engine's sessions and the registry of its operation groups.

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/definition.ts`](../definition.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/pi/service/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](fork.ts.md)
- [`packages/harness-bridge/src/pi/service/images.ts`](images.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/marks.ts`](marks.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](models.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](protocol.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](search.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](setAgent.ts.md)
- [`packages/harness-bridge/src/pi/service/structuredOutput.ts`](structuredOutput.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/service/usageMeters.ts`](usageMeters.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/pi/service/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](fork.ts.md)
- [`packages/harness-bridge/src/pi/service/images.ts`](images.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](main.ts.md)
- [`packages/harness-bridge/src/pi/service/marks.ts`](marks.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](setAgent.ts.md)
- [`packages/harness-bridge/src/pi/service/structuredOutput.ts`](structuredOutput.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/service/usageMeters.ts`](usageMeters.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OperationGroup`](#interface-OperationGroup) | type | ×20 | ×20 |  | `packages/harness-bridge/src/pi/service/sessionMethods.ts:51-57` |
| [`loadExtraModules`](#interface-loadExtraModules) | function | ×2 | ×2 | Loads extra modules by absolute path: a default export function is a service module, an object an operation group. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:98-107` |
| [`GroupContext`](#interface-GroupContext) | type | ×1 | ×3 | What an operation group gets inside the service: the service and the state the groups share. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:44-49` |
| [`PI_BARE_CAPABILITIES`](#interface-PI_BARE_CAPABILITIES) | constant | ×1 | ×1 | The capabilities of `pi-bare` as the built-in operation groups declare them. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:83` |
| [`WireHarness`](#interface-WireHarness) | type | ×1 | ×1 | A harness as it crosses the wire: its capabilities as an array. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:86` |
| [`servedMethods`](#interface-servedMethods) | function | ×1 | ×1 | Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:92-95` |
| [`sessionMethods`](#interface-sessionMethods) | function | ×1 | ×1 | The service module of the sessions, with the built-in operation groups and `extraGroups`. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:110-132` |
| [`ExtraModules`](#interface-ExtraModules) | type | ×0 | ×0 | The service modules and operation groups of a launch's extra modules. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:89` |

<a id="interface-OperationGroup"></a>

**`OperationGroup`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:51-57` · type · ×20 files · ×20 uses

```ts
export type OperationGroup
```

<a id="interface-loadExtraModules"></a>

**`loadExtraModules`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:98-107` · function · ×2 files · ×2 uses

```ts
export async function loadExtraModules(paths: readonly string[]): Promise<ExtraModules>
```

Loads extra modules by absolute path: a default export function is a service module, an object an operation group.

<a id="interface-GroupContext"></a>

**`GroupContext`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:44-49` · type · ×1 files · ×3 uses

```ts
export type GroupContext
```

What an operation group gets inside the service: the service and the state the groups share.

<a id="interface-PI_BARE_CAPABILITIES"></a>

**`PI_BARE_CAPABILITIES`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:83` · constant · ×1 files · ×1 uses

```ts
export const PI_BARE_CAPABILITIES: readonly Capability[]
```

The capabilities of `pi-bare` as the built-in operation groups declare them.

<a id="interface-WireHarness"></a>

**`WireHarness`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:86` · type · ×1 files · ×1 uses

```ts
export type WireHarness
```

A harness as it crosses the wire: its capabilities as an array.

<a id="interface-servedMethods"></a>

**`servedMethods`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:92-95` · function · ×1 files · ×1 uses

```ts
export function servedMethods(extraGroups: readonly OperationGroup[] = []): string[]
```

Every method a service with the built-in groups and `extraGroups` answers, besides the core ones.

<a id="interface-sessionMethods"></a>

**`sessionMethods`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:110-132` · function · ×1 files · ×1 uses

```ts
export function sessionMethods(extraGroups: readonly OperationGroup[] = []): ServiceModule
```

The service module of the sessions, with the built-in operation groups and `extraGroups`.

<a id="interface-ExtraModules"></a>

**`ExtraModules`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:89` · type · ×0 files · ×0 uses

```ts
export type ExtraModules
```

The service modules and operation groups of a launch's extra modules.
