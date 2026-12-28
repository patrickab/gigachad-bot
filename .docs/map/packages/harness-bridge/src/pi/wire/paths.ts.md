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
| [`defaultSessionsDir`](#interface-defaultSessionsDir) | function | ×4 | ×5 | The directory of the session files a Pi service serves for `agentDir` when the consumer names none: Pi's own. | `packages/harness-bridge/src/pi/wire/paths.ts:35-37` |
| [`servicePaths`](#interface-servicePaths) | function | ×3 | ×6 |  | `packages/harness-bridge/src/pi/wire/paths.ts:39-48` |
| [`ServicePaths`](#interface-ServicePaths) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/paths.ts:18-27` |
| [`defaultStateDir`](#interface-defaultStateDir) | function | ×2 | ×2 | The state dir a Pi service uses for `agentDir` when the consumer names none. | `packages/harness-bridge/src/pi/wire/paths.ts:30-32` |
| [`isInside`](#interface-isInside) | function | ×2 | ×3 | Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed). | `packages/harness-bridge/src/pi/wire/paths.ts:51-55` |

<a id="interface-defaultSessionsDir"></a>

**`defaultSessionsDir`** · `packages/harness-bridge/src/pi/wire/paths.ts:35-37` · function · ×4 files · ×5 uses

```ts
export function defaultSessionsDir(agentDir: string): string
```

The directory of the session files a Pi service serves for `agentDir` when the consumer names none: Pi's own.

<a id="interface-servicePaths"></a>

**`servicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:39-48` · function · ×3 files · ×6 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```

<a id="interface-ServicePaths"></a>

**`ServicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:18-27` · type · ×2 files · ×3 uses

```ts
export type ServicePaths
```

<a id="interface-defaultStateDir"></a>

**`defaultStateDir`** · `packages/harness-bridge/src/pi/wire/paths.ts:30-32` · function · ×2 files · ×2 uses

```ts
export function defaultStateDir(agentDir: string): string
```

The state dir a Pi service uses for `agentDir` when the consumer names none.

<a id="interface-isInside"></a>

**`isInside`** · `packages/harness-bridge/src/pi/wire/paths.ts:51-55` · function · ×2 files · ×3 uses

```ts
export function isInside(path: string, directory: string): boolean
```

Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed).
