# `pi-host/src/host/local/paths.ts`

Where Pi keeps session files on this machine, resolved the way Pi 1.5.2 does.

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imported by

- [`pi-host/src/host/local/delete-turn.ts`](delete-turn.ts.md)
- [`pi-host/src/host/local/fork.ts`](fork.ts.md)
- [`pi-host/src/host/local/holders.ts`](holders.ts.md)
- [`pi-host/src/host/local/index.ts`](index.ts.md)
- [`pi-host/src/host/local/sandbox.ts`](sandbox.ts.md)
- [`pi-host/src/host/local/sessions.ts`](sessions.ts.md)
- [`pi-host/src/host/local/watch.ts`](watch.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sessionsRoot`](#interface-sessionsRoot) | function | ×5 | ×9 | Root of the live session files. | `pi-host/src/host/local/paths.ts:31-33` |
| [`cwdSessionDir`](#interface-cwdSessionDir) | function | ×4 | ×4 | Directory holding the sessions of `cwd` under `root` (flat when the session dir is overridden). | `pi-host/src/host/local/paths.ts:71-73` |
| [`agentDir`](#interface-agentDir) | function | ×2 | ×4 | Pi's agent config dir. | `pi-host/src/host/local/paths.ts:19-22` |
| [`archiveRoot`](#interface-archiveRoot) | function | ×2 | ×7 | Root of archived session files, a sibling of the live root (`sessions` -> `sessions-archive`). | `pi-host/src/host/local/paths.ts:36-39` |
| [`factoryRoot`](#interface-factoryRoot) | function | ×1 | ×2 | The factory plugin's data (task records, task sessions, repository settings), always under the agent dir. | `pi-host/src/host/local/paths.ts:42-44` |
| [`factorySessionsRoot`](#interface-factorySessionsRoot) | function | ×1 | ×2 | Root of the factory task sessions, which the factory plugin writes apart from the live root so `pi -r` and the session… | `pi-host/src/host/local/paths.ts:50-52` |
| [`factoryWavesRoot`](#interface-factoryWavesRoot) | function | ×1 | ×2 | The factory's waves: a wave reviewer's sessions lie in `&lt;wave id>.reviews/`, one level down. | `pi-host/src/host/local/paths.ts:55-57` |
| [`isInside`](#interface-isInside) | function | ×1 | ×4 | True when `path` lies inside `root`. | `pi-host/src/host/local/paths.ts:76-79` |
| [`memoryStoreRoot`](#interface-memoryStoreRoot) | function | ×1 | ×2 | The factory core's memory-store root: `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`. | `pi-host/src/host/local/paths.ts:60-63` |
| [`cwdDirName`](#interface-cwdDirName) | function | ×0 | ×0 | Pi's per-cwd directory name: leading separator dropped, `/`, `\` and `:` replaced by `-`. | `pi-host/src/host/local/paths.ts:66-68` |

<a id="interface-sessionsRoot"></a>

**`sessionsRoot`** · `pi-host/src/host/local/paths.ts:31-33` · function · ×5 files · ×9 uses

```ts
export function sessionsRoot(): string
```

Root of the live session files.

<a id="interface-cwdSessionDir"></a>

**`cwdSessionDir`** · `pi-host/src/host/local/paths.ts:71-73` · function · ×4 files · ×4 uses

```ts
export function cwdSessionDir(root: string, cwd: string): string
```

Directory holding the sessions of `cwd` under `root` (flat when the session dir is overridden).

<a id="interface-agentDir"></a>

**`agentDir`** · `pi-host/src/host/local/paths.ts:19-22` · function · ×2 files · ×4 uses

```ts
export function agentDir(): string
```

Pi's agent config dir.

<a id="interface-archiveRoot"></a>

**`archiveRoot`** · `pi-host/src/host/local/paths.ts:36-39` · function · ×2 files · ×7 uses

```ts
export function archiveRoot(): string
```

Root of archived session files, a sibling of the live root (`sessions` -> `sessions-archive`).

<a id="interface-factoryRoot"></a>

**`factoryRoot`** · `pi-host/src/host/local/paths.ts:42-44` · function · ×1 files · ×2 uses

```ts
export function factoryRoot(): string
```

The factory plugin's data (task records, task sessions, repository settings), always under the agent dir.

<a id="interface-factorySessionsRoot"></a>

**`factorySessionsRoot`** · `pi-host/src/host/local/paths.ts:50-52` · function · ×1 files · ×2 uses

```ts
export function factorySessionsRoot(): string
```

Root of the factory task sessions, which the factory plugin writes apart from the live root so `pi -r` and the
session picker never list them, also when `PI_CODING_AGENT_SESSION_DIR` overrides the live root.

<a id="interface-factoryWavesRoot"></a>

**`factoryWavesRoot`** · `pi-host/src/host/local/paths.ts:55-57` · function · ×1 files · ×2 uses

```ts
export function factoryWavesRoot(): string
```

The factory's waves: a wave reviewer's sessions lie in `<wave id>.reviews/`, one level down.

<a id="interface-isInside"></a>

**`isInside`** · `pi-host/src/host/local/paths.ts:76-79` · function · ×1 files · ×4 uses

```ts
export function isInside(root: string, path: string): boolean
```

True when `path` lies inside `root`.

<a id="interface-memoryStoreRoot"></a>

**`memoryStoreRoot`** · `pi-host/src/host/local/paths.ts:60-63` · function · ×1 files · ×2 uses

```ts
export function memoryStoreRoot(): string
```

The factory core's memory-store root: `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`.

<a id="interface-cwdDirName"></a>

**`cwdDirName`** · `pi-host/src/host/local/paths.ts:66-68` · function · ×0 files · ×0 uses

```ts
export function cwdDirName(cwd: string): string
```

Pi's per-cwd directory name: leading separator dropped, `/`, `\` and `:` replaced by `-`.
