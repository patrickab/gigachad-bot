# `pi-host/src/tools/process.ts`

The `terminal` tool of gigachad's MCP tool server (contract gigachad-tool-server): long-running and interactive…

## Directory

- [`pi-host/src/tools/`](../tools.md)

## Imports

- [`pi-host/src/auth.ts`](../auth.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)
- [`pi-host/src/tools/childEnv.ts`](childEnv.ts.md)
- [`pi-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`pi-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`pi-host/src/tools/host.ts`](host.ts.md)
- [`pi-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toolsStateDir`](#interface-toolsStateDir) | constant | ×2 | ×2 | The tool server's state (`terminal/`, `tool-server.json`): one per pi-host, so production sets its own. | `pi-host/src/tools/process.ts:61` |
| [`processTools`](#interface-processTools) | constant | ×1 | ×1 | The `terminal` tool with the production state directory and tmux socket; its watcher runs for pi-host's lifetime. | `pi-host/src/tools/process.ts:94` |
| [`ProcessTools`](#interface-ProcessTools) | type | ×0 | ×0 |  | `pi-host/src/tools/process.ts:52-58` |
| [`ProcessToolsOptions`](#interface-ProcessToolsOptions) | type | ×0 | ×0 |  | `pi-host/src/tools/process.ts:42-50` |
| [`createProcessTools`](#interface-createProcessTools) | function | ×0 | ×0 | The `terminal` tool over `options`, and its watcher, already running. | `pi-host/src/tools/process.ts:143-455` |

<a id="interface-toolsStateDir"></a>

**`toolsStateDir`** · `pi-host/src/tools/process.ts:61` · constant · ×2 files · ×2 uses

```ts
export const toolsStateDir
```

The tool server's state (`terminal/`, `tool-server.json`): one per pi-host, so production sets its own.

<a id="interface-processTools"></a>

**`processTools`** · `pi-host/src/tools/process.ts:94` · constant · ×1 files · ×1 uses

```ts
export const processTools: ToolFactory
```

The `terminal` tool with the production state directory and tmux socket; its watcher runs for pi-host's lifetime.

<a id="interface-ProcessTools"></a>

**`ProcessTools`** · `pi-host/src/tools/process.ts:52-58` · type · ×0 files · ×0 uses

```ts
export type ProcessTools
```

<a id="interface-ProcessToolsOptions"></a>

**`ProcessToolsOptions`** · `pi-host/src/tools/process.ts:42-50` · type · ×0 files · ×0 uses

```ts
export type ProcessToolsOptions
```

<a id="interface-createProcessTools"></a>

**`createProcessTools`** · `pi-host/src/tools/process.ts:143-455` · function · ×0 files · ×0 uses

```ts
export function createProcessTools(deps: ToolDeps, options: ProcessToolsOptions): ProcessTools
```

The `terminal` tool over `options`, and its watcher, already running.
