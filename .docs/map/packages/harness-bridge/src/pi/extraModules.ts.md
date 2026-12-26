# `packages/harness-bridge/src/pi/extraModules.ts`

Loads the extra modules a launch names (`ServiceLaunch.extraModules`; only tests name any): the service registers what…

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/service/server.ts`](service/server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](service/main.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadExtraModules`](#interface-loadExtraModules) | function | ×1 | ×1 | Loads extra modules by absolute path: a default export function is a service module, an object an operation group. | `packages/harness-bridge/src/pi/extraModules.ts:12-21` |
| [`ExtraModules`](#interface-ExtraModules) | type | ×0 | ×0 | The service modules and operation groups of a launch's extra modules. | `packages/harness-bridge/src/pi/extraModules.ts:9` |

<a id="interface-loadExtraModules"></a>

**`loadExtraModules`** · `packages/harness-bridge/src/pi/extraModules.ts:12-21` · function · ×1 files · ×1 uses

```ts
export async function loadExtraModules(paths: readonly string[]): Promise<ExtraModules>
```

Loads extra modules by absolute path: a default export function is a service module, an object an operation group.

<a id="interface-ExtraModules"></a>

**`ExtraModules`** · `packages/harness-bridge/src/pi/extraModules.ts:9` · type · ×0 files · ×0 uses

```ts
export type ExtraModules
```

The service modules and operation groups of a launch's extra modules.
