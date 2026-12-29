# `packages/harness-bridge/src/pi/wire/paths.ts`

Where the Pi service keeps its files and where its socket lies.

Provides:
- The same socket path for every process from the same state dir

Facts:
- A socket path too long for a unix socket is replaced by one in `/tmp` named by a hash of the state dir; not `os.tmpdir()`, since processes may differ in `TMPDIR`
- `isInside` compares paths only and follows no symlinks

## Directory

- [`packages/harness-bridge/src/pi/wire/`](../wire.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../../../agent-factory/scripts/measure-looks.ts.md)
- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](../service/server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`defaultSessionsDir`](#interface-defaultSessionsDir) | function | ×4 | ×5 |  | `packages/harness-bridge/src/pi/wire/paths.ts:26-28` |
| [`servicePaths`](#interface-servicePaths) | function | ×3 | ×6 |  | `packages/harness-bridge/src/pi/wire/paths.ts:30-39` |
| [`ServicePaths`](#interface-ServicePaths) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/paths.ts:11-20` |
| [`defaultStateDir`](#interface-defaultStateDir) | function | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/paths.ts:22-24` |
| [`isInside`](#interface-isInside) | function | ×2 | ×2 | Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed). | `packages/harness-bridge/src/pi/wire/paths.ts:42-46` |

<a id="interface-defaultSessionsDir"></a>

**`defaultSessionsDir`** · `packages/harness-bridge/src/pi/wire/paths.ts:26-28` · function · ×4 files · ×5 uses

```ts
export function defaultSessionsDir(agentDir: string): string
```

<a id="interface-servicePaths"></a>

**`servicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:30-39` · function · ×3 files · ×6 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```

<a id="interface-ServicePaths"></a>

**`ServicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:11-20` · type · ×2 files · ×3 uses

```ts
export type ServicePaths
```

<a id="interface-defaultStateDir"></a>

**`defaultStateDir`** · `packages/harness-bridge/src/pi/wire/paths.ts:22-24` · function · ×2 files · ×2 uses

```ts
export function defaultStateDir(agentDir: string): string
```

<a id="interface-isInside"></a>

**`isInside`** · `packages/harness-bridge/src/pi/wire/paths.ts:42-46` · function · ×2 files · ×2 uses

```ts
export function isInside(path: string, directory: string): boolean
```

Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed).
