# `packages/harness-bridge/src/handedOnEnvironment.ts`

The allow-list of environment variables that reach agents' shell commands and the factory's detached runners. A…

## Directory

- [`packages/harness-bridge/src/`](../src.md)

## Imports

- [`packages/harness-bridge/src/handedOnEnvironment.json`](handedOnEnvironment.json.md)

## Imported by

- [`packages/harness-bridge/src/pi/launch.ts`](pi/launch.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isHandedOn`](#interface-isHandedOn) | function | ×1 | ×1 | Whether a variable of this name reaches agents' commands and the factory's runners. | `packages/harness-bridge/src/handedOnEnvironment.ts:19-23` |
| [`Environment`](#interface-Environment) | type | ×0 | ×0 |  | `packages/harness-bridge/src/handedOnEnvironment.ts:6` |
| [`handedOnEnvironment`](#interface-handedOnEnvironment) | function | ×0 | ×0 | `environment` with only the variables that are handed on. | `packages/harness-bridge/src/handedOnEnvironment.ts:26-28` |

<a id="interface-isHandedOn"></a>

**`isHandedOn`** · `packages/harness-bridge/src/handedOnEnvironment.ts:19-23` · function · ×1 files · ×1 uses

```ts
export function isHandedOn(name: string): boolean
```

Whether a variable of this name reaches agents' commands and the factory's runners.

<a id="interface-Environment"></a>

**`Environment`** · `packages/harness-bridge/src/handedOnEnvironment.ts:6` · type · ×0 files · ×0 uses

```ts
export type Environment
```

<a id="interface-handedOnEnvironment"></a>

**`handedOnEnvironment`** · `packages/harness-bridge/src/handedOnEnvironment.ts:26-28` · function · ×0 files · ×0 uses

```ts
export function handedOnEnvironment(environment: Environment): Environment
```

`environment` with only the variables that are handed on.
