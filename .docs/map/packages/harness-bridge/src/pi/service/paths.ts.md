# `packages/harness-bridge/src/pi/service/paths.ts`

Where a Pi service keeps its state inside its `stateDir`, and where its unix socket lies.

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imported by

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isInside`](#interface-isInside) | function | ×2 | ×3 | Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed). | `packages/harness-bridge/src/pi/service/paths.ts:45-49` |
| [`servicePaths`](#interface-servicePaths) | function | ×2 | ×4 |  | `packages/harness-bridge/src/pi/service/paths.ts:33-42` |
| [`ServicePaths`](#interface-ServicePaths) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/paths.ts:17-26` |
| [`defaultStateDir`](#interface-defaultStateDir) | function | ×1 | ×1 | The state dir a Pi service uses for `agentDir` when the consumer names none. | `packages/harness-bridge/src/pi/service/paths.ts:29-31` |

<a id="interface-isInside"></a>

**`isInside`** · `packages/harness-bridge/src/pi/service/paths.ts:45-49` · function · ×2 files · ×3 uses

```ts
export function isInside(path: string, directory: string): boolean
```

Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed).

<a id="interface-servicePaths"></a>

**`servicePaths`** · `packages/harness-bridge/src/pi/service/paths.ts:33-42` · function · ×2 files · ×4 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```

<a id="interface-ServicePaths"></a>

**`ServicePaths`** · `packages/harness-bridge/src/pi/service/paths.ts:17-26` · type · ×1 files · ×1 uses

```ts
export type ServicePaths
```

<a id="interface-defaultStateDir"></a>

**`defaultStateDir`** · `packages/harness-bridge/src/pi/service/paths.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function defaultStateDir(agentDir: string): string
```

The state dir a Pi service uses for `agentDir` when the consumer names none.
