# `packages/agent-factory/src/pi/map-tools.ts`

The map tools of every agent over the `repo-map` package: `map_read` and `map_write`.

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mapToolContext`](#interface-mapToolContext) | function | ×2 | ×4 | The map context of the repository `cwd` is a checkout of, at `commit`. | `packages/agent-factory/src/pi/map-tools.ts:64-66` |
| [`registerSupervisorMapRead`](#interface-registerSupervisorMapRead) | function | ×2 | ×2 | A supervisor session's read-only `map_read`: the repository its cwd is a checkout of, at HEAD; no plan, so nothing is… | `packages/agent-factory/src/pi/map-tools.ts:364-366` |
| [`MAP_TOOL_SPECS`](#interface-MAP_TOOL_SPECS) | constant | ×1 | ×2 | The map tools on a full context, Pi-free: the agent tool table (`agent-tools.ts`) serves them too. | `packages/agent-factory/src/pi/map-tools.ts:328-349` |
| [`MapTool`](#interface-MapTool) | type | ×1 | ×1 |  | `packages/agent-factory/src/pi/map-tools.ts:77` |
| [`MapToolContext`](#interface-MapToolContext) | type | ×1 | ×6 | `writes`: the only directories `map_write` may write (a scout's); `scoutDir`: where its writes are recorded. | `packages/agent-factory/src/pi/map-tools.ts:57` |
| [`registerMapTools`](#interface-registerMapTools) | function | ×1 | ×1 | Registers the map tools `names`; `context` is asked at every call. | `packages/agent-factory/src/pi/map-tools.ts:357-359` |
| [`MAP_TOOLS`](#interface-MAP_TOOLS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/map-tools.ts:47` |
| [`MapAgent`](#interface-MapAgent) | type | ×0 | ×0 | Who calls the map tools: its role, the author its writes name, its plan (null: none) and pi session. | `packages/agent-factory/src/pi/map-tools.ts:51` |
| [`MapToolName`](#interface-MapToolName) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/map-tools.ts:48` |

<a id="interface-mapToolContext"></a>

**`mapToolContext`** · `packages/agent-factory/src/pi/map-tools.ts:64-66` · function · ×2 files · ×4 uses

```ts
export async function mapToolContext(cwd: string, commit: string, agent: MapAgent): Promise<MapToolContext>
```

The map context of the repository `cwd` is a checkout of, at `commit`.

<a id="interface-registerSupervisorMapRead"></a>

**`registerSupervisorMapRead`** · `packages/agent-factory/src/pi/map-tools.ts:364-366` · function · ×2 files · ×2 uses

```ts
export function registerSupervisorMapRead(pi: ExtensionAPI, exposure: ToolExposure = "direct"): void
```

A supervisor session's read-only `map_read`: the repository its cwd is a checkout of, at HEAD; no plan, so nothing is logged.

<a id="interface-MAP_TOOL_SPECS"></a>

**`MAP_TOOL_SPECS`** · `packages/agent-factory/src/pi/map-tools.ts:328-349` · constant · ×1 files · ×2 uses

```ts
export const MAP_TOOL_SPECS
```

The map tools on a full context, Pi-free: the agent tool table (`agent-tools.ts`) serves them too.

<a id="interface-MapTool"></a>

**`MapTool`** · `packages/agent-factory/src/pi/map-tools.ts:77` · type · ×1 files · ×1 uses

```ts
export type MapTool<Params, Context>
```

<a id="interface-MapToolContext"></a>

**`MapToolContext`** · `packages/agent-factory/src/pi/map-tools.ts:57` · type · ×1 files · ×6 uses

```ts
export type MapToolContext
```

`writes`: the only directories `map_write` may write (a scout's); `scoutDir`: where its writes are recorded.

<a id="interface-registerMapTools"></a>

**`registerMapTools`** · `packages/agent-factory/src/pi/map-tools.ts:357-359` · function · ×1 files · ×1 uses

```ts
export function registerMapTools(pi: ExtensionAPI, names: readonly MapToolName[], context: MapContextOf): void
```

Registers the map tools `names`; `context` is asked at every call.

<a id="interface-MAP_TOOLS"></a>

**`MAP_TOOLS`** · `packages/agent-factory/src/pi/map-tools.ts:47` · constant · ×0 files · ×0 uses

```ts
export const MAP_TOOLS
```

<a id="interface-MapAgent"></a>

**`MapAgent`** · `packages/agent-factory/src/pi/map-tools.ts:51` · type · ×0 files · ×0 uses

```ts
export type MapAgent
```

Who calls the map tools: its role, the author its writes name, its plan (null: none) and pi session.

<a id="interface-MapToolName"></a>

**`MapToolName`** · `packages/agent-factory/src/pi/map-tools.ts:48` · type · ×0 files · ×0 uses

```ts
export type MapToolName
```
