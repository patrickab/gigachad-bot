# `src/pi/service/paths.ts`

Pure path rules of a Pi service's state dir and unix socket, and the path-inside-directory check.

Socket is <stateDir>/service.sock while it fits 100 bytes, else /tmp/harness-bridge-pi-<sha256 prefix of the state dir>.sock; other state files are service.log, events/, own-writes.json.

Consumes:
- nothing (pure)

Provides:
- servicePaths, defaultStateDir, ServicePaths
- isInside: whether a path is a directory or lies below it, by path alone; used by the entry (index.ts) and the catalogue to keep stateDir out of Pi's sessions directory

Invariants:
- Every process derives the same socket path from the same stateDir

## Directory

- [`src/pi/service/`](../service.md)

## Imported by

- [`src/pi/catalogue.ts`](../catalogue.ts.md)
- [`src/pi/client.ts`](../client.ts.md)
- [`src/pi/index.ts`](../index.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isInside`](#interface-isInside) | function | ×2 | ×3 | Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed). | `src/pi/service/paths.ts:45-49` |
| [`servicePaths`](#interface-servicePaths) | function | ×2 | ×4 |  | `src/pi/service/paths.ts:33-42` |
| [`ServicePaths`](#interface-ServicePaths) | type | ×1 | ×1 |  | `src/pi/service/paths.ts:17-26` |
| [`defaultStateDir`](#interface-defaultStateDir) | function | ×1 | ×1 | The state dir a Pi service uses for `agentDir` when the consumer names none. | `src/pi/service/paths.ts:29-31` |

<a id="interface-isInside"></a>

**`isInside`** · `src/pi/service/paths.ts:45-49` · function · ×2 files · ×3 uses

```ts
export function isInside(path: string, directory: string): boolean
```

Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed).

<a id="interface-servicePaths"></a>

**`servicePaths`** · `src/pi/service/paths.ts:33-42` · function · ×2 files · ×4 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```

<a id="interface-ServicePaths"></a>

**`ServicePaths`** · `src/pi/service/paths.ts:17-26` · type · ×1 files · ×1 uses

```ts
export type ServicePaths
```

<a id="interface-defaultStateDir"></a>

**`defaultStateDir`** · `src/pi/service/paths.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function defaultStateDir(agentDir: string): string
```

The state dir a Pi service uses for `agentDir` when the consumer names none.
