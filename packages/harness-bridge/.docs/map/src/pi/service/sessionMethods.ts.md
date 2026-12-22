# `src/pi/service/sessionMethods.ts`

Registers the session methods and lists every operation group of the Pi service.

OPERATION_GROUPS lists the built-in groups; each declares capabilities and the exact methods it registers (checked at registration). The client counts these methods as served and replaces a service lacking one. Two groups (structuredOutput, contextEdits) register no method and only declare capabilities. loadExtraModules and the extra-group path serve tests.

Consumes:
- every group module under service/
- SessionCatalogue, ModelList, Sessions, TurnControl

Provides:
- sessionMethods, servedMethods, PI_BARE_CAPABILITIES, loadExtraModules, OperationGroup, GroupContext

Invariants:
- A group registers exactly the methods it names

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/catalogue.ts`](../catalogue.ts.md)
- [`src/pi/definition.ts`](../definition.ts.md)
- [`src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`src/pi/service/commands.ts`](commands.ts.md)
- [`src/pi/service/contextEdits.ts`](contextEdits.ts.md)
- [`src/pi/service/contextUsage.ts`](contextUsage.ts.md)
- [`src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`src/pi/service/fork.ts`](fork.ts.md)
- [`src/pi/service/images.ts`](images.ts.md)
- [`src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`src/pi/service/marks.ts`](marks.ts.md)
- [`src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`src/pi/service/models.ts`](models.ts.md)
- [`src/pi/service/protocol.ts`](protocol.ts.md)
- [`src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`src/pi/service/search.ts`](search.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)
- [`src/pi/service/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/service/setAgent.ts`](setAgent.ts.md)
- [`src/pi/service/structuredOutput.ts`](structuredOutput.ts.md)
- [`src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`src/pi/service/usageMeters.ts`](usageMeters.ts.md)

## Imported by

- [`src/pi/client.ts`](../client.ts.md)
- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`src/pi/service/commands.ts`](commands.ts.md)
- [`src/pi/service/contextEdits.ts`](contextEdits.ts.md)
- [`src/pi/service/contextUsage.ts`](contextUsage.ts.md)
- [`src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`src/pi/service/fork.ts`](fork.ts.md)
- [`src/pi/service/images.ts`](images.ts.md)
- [`src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`src/pi/service/main.ts`](main.ts.md)
- [`src/pi/service/marks.ts`](marks.ts.md)
- [`src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`src/pi/service/search.ts`](search.ts.md)
- [`src/pi/service/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`src/pi/service/setAgent.ts`](setAgent.ts.md)
- [`src/pi/service/structuredOutput.ts`](structuredOutput.ts.md)
- [`src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`src/pi/service/usageMeters.ts`](usageMeters.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OperationGroup`](#interface-OperationGroup) | type | ×19 | ×19 |  | `src/pi/service/sessionMethods.ts:50-56` |
| [`loadExtraModules`](#interface-loadExtraModules) | function | ×2 | ×2 | Loads extra modules by absolute path: a default export function is a service module, an object an operation group. | `src/pi/service/sessionMethods.ts:96-105` |
| [`GroupContext`](#interface-GroupContext) | type | ×1 | ×3 | What an operation group gets inside the service: the service and the state the groups share. | `src/pi/service/sessionMethods.ts:43-48` |
| [`PI_BARE_CAPABILITIES`](#interface-PI_BARE_CAPABILITIES) | constant | ×1 | ×1 | The capabilities of `pi-bare` as the built-in operation groups declare them. | `src/pi/service/sessionMethods.ts:81` |
| [`WireHarness`](#interface-WireHarness) | type | ×1 | ×1 | A harness as it crosses the wire: its capabilities as an array. | `src/pi/service/sessionMethods.ts:84` |
| [`servedMethods`](#interface-servedMethods) | function | ×1 | ×1 | Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. | `src/pi/service/sessionMethods.ts:90-93` |
| [`sessionMethods`](#interface-sessionMethods) | function | ×1 | ×1 | The service module of the sessions, with the built-in operation groups and `extraGroups`. | `src/pi/service/sessionMethods.ts:108-130` |
| [`ExtraModules`](#interface-ExtraModules) | type | ×0 | ×0 | The service modules and operation groups of a launch's extra modules. | `src/pi/service/sessionMethods.ts:87` |

<a id="interface-OperationGroup"></a>

**`OperationGroup`** · `src/pi/service/sessionMethods.ts:50-56` · type · ×19 files · ×19 uses

```ts
export type OperationGroup
```

<a id="interface-loadExtraModules"></a>

**`loadExtraModules`** · `src/pi/service/sessionMethods.ts:96-105` · function · ×2 files · ×2 uses

```ts
export async function loadExtraModules(paths: readonly string[]): Promise<ExtraModules>
```

Loads extra modules by absolute path: a default export function is a service module, an object an operation group.

<a id="interface-GroupContext"></a>

**`GroupContext`** · `src/pi/service/sessionMethods.ts:43-48` · type · ×1 files · ×3 uses

```ts
export type GroupContext
```

What an operation group gets inside the service: the service and the state the groups share.

<a id="interface-PI_BARE_CAPABILITIES"></a>

**`PI_BARE_CAPABILITIES`** · `src/pi/service/sessionMethods.ts:81` · constant · ×1 files · ×1 uses

```ts
export const PI_BARE_CAPABILITIES: readonly Capability[]
```

The capabilities of `pi-bare` as the built-in operation groups declare them.

<a id="interface-WireHarness"></a>

**`WireHarness`** · `src/pi/service/sessionMethods.ts:84` · type · ×1 files · ×1 uses

```ts
export type WireHarness
```

A harness as it crosses the wire: its capabilities as an array.

<a id="interface-servedMethods"></a>

**`servedMethods`** · `src/pi/service/sessionMethods.ts:90-93` · function · ×1 files · ×1 uses

```ts
export function servedMethods(extraGroups: readonly OperationGroup[] = []): string[]
```

Every method a service with the built-in groups and `extraGroups` answers, besides the core ones.

<a id="interface-sessionMethods"></a>

**`sessionMethods`** · `src/pi/service/sessionMethods.ts:108-130` · function · ×1 files · ×1 uses

```ts
export function sessionMethods(extraGroups: readonly OperationGroup[] = []): ServiceModule
```

The service module of the sessions, with the built-in operation groups and `extraGroups`.

<a id="interface-ExtraModules"></a>

**`ExtraModules`** · `src/pi/service/sessionMethods.ts:87` · type · ×0 files · ×0 uses

```ts
export type ExtraModules
```

The service modules and operation groups of a launch's extra modules.
