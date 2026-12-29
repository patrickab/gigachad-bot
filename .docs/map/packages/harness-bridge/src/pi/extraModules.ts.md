# `packages/harness-bridge/src/pi/extraModules.ts`

Loads the extra modules a Pi service launch names, which add service methods or operation groups.

Consumes:
- Modules at absolute paths whose default export is a service module (a function) or an operation group (an object with capabilities, methods and register)

Provides:
- The loaded modules split into service modules and operation groups; any other default export throws

Facts:
- The client loads them too, to know which methods a current service must answer, so an extra module's code also runs in every connecting program that names it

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
| [`loadExtraModules`](#interface-loadExtraModules) | function | ×1 | ×1 | Loads extra modules by absolute path: a default export function is a service module, an object an operation group. | `packages/harness-bridge/src/pi/extraModules.ts:8-17` |
| [`ExtraModules`](#interface-ExtraModules) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/extraModules.ts:5` |

<a id="interface-loadExtraModules"></a>

**`loadExtraModules`** · `packages/harness-bridge/src/pi/extraModules.ts:8-17` · function · ×1 files · ×1 uses

```ts
export async function loadExtraModules(paths: readonly string[]): Promise<ExtraModules>
```

Loads extra modules by absolute path: a default export function is a service module, an object an operation group.

<a id="interface-ExtraModules"></a>

**`ExtraModules`** · `packages/harness-bridge/src/pi/extraModules.ts:5` · type · ×0 files · ×0 uses

```ts
export type ExtraModules
```
