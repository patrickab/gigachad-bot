# `packages/agent-factory/src/actions/map-tools.ts`

The map tools of every agent over the `repo-map` package: `map_read` and `map_write`.

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](../pi/map-tools.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAP_TOOL_SPECS`](#interface-MAP_TOOL_SPECS) | constant | ×2 | ×4 | The map tools on a full context, Pi-free: the agent tool table (`agent-tools.ts`) serves them too. | `packages/agent-factory/src/actions/map-tools.ts:296-317` |
| [`MapTool`](#interface-MapTool) | type | ×2 | ×2 |  | `packages/agent-factory/src/actions/map-tools.ts:70` |
| [`MapToolContext`](#interface-MapToolContext) | type | ×2 | ×8 | `writes`: the only directories `map_write` may write (a scout's); `scoutDir`: where its writes are recorded. | `packages/agent-factory/src/actions/map-tools.ts:55` |
| [`mapToolContext`](#interface-mapToolContext) | function | ×2 | ×4 | The map context of the repository `cwd` is a checkout of, at `commit`. | `packages/agent-factory/src/actions/map-tools.ts:62-64` |
| [`MapToolName`](#interface-MapToolName) | type | ×1 | ×3 |  | `packages/agent-factory/src/actions/map-tools.ts:46` |
| [`SUPERVISOR_MAP_READ`](#interface-SUPERVISOR_MAP_READ) | constant | ×1 | ×1 | A supervisor session's read-only `map_read`: no plan, so nothing is logged. | `packages/agent-factory/src/actions/map-tools.ts:320` |
| [`mapLocation`](#interface-mapLocation) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/map-tools.ts:57-59` |
| [`MAP_TOOLS`](#interface-MAP_TOOLS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/map-tools.ts:45` |
| [`MapAgent`](#interface-MapAgent) | type | ×0 | ×0 | Who calls the map tools: its role, the author its writes name, its plan (null: none) and pi session. | `packages/agent-factory/src/actions/map-tools.ts:49` |
| [`MapLocation`](#interface-MapLocation) | type | ×0 | ×0 | The map's store, a checkout of its repository and the commit pages are read at and writes checked against. | `packages/agent-factory/src/actions/map-tools.ts:52` |

<a id="interface-MAP_TOOL_SPECS"></a>

**`MAP_TOOL_SPECS`** · `packages/agent-factory/src/actions/map-tools.ts:296-317` · constant · ×2 files · ×4 uses

```ts
export const MAP_TOOL_SPECS
```

The map tools on a full context, Pi-free: the agent tool table (`agent-tools.ts`) serves them too.

<a id="interface-MapTool"></a>

**`MapTool`** · `packages/agent-factory/src/actions/map-tools.ts:70` · type · ×2 files · ×2 uses

```ts
export type MapTool<Params, Context>
```

<a id="interface-MapToolContext"></a>

**`MapToolContext`** · `packages/agent-factory/src/actions/map-tools.ts:55` · type · ×2 files · ×8 uses

```ts
export type MapToolContext
```

`writes`: the only directories `map_write` may write (a scout's); `scoutDir`: where its writes are recorded.

<a id="interface-mapToolContext"></a>

**`mapToolContext`** · `packages/agent-factory/src/actions/map-tools.ts:62-64` · function · ×2 files · ×4 uses

```ts
export async function mapToolContext(cwd: string, commit: string, agent: MapAgent): Promise<MapToolContext>
```

The map context of the repository `cwd` is a checkout of, at `commit`.

<a id="interface-MapToolName"></a>

**`MapToolName`** · `packages/agent-factory/src/actions/map-tools.ts:46` · type · ×1 files · ×3 uses

```ts
export type MapToolName
```

<a id="interface-SUPERVISOR_MAP_READ"></a>

**`SUPERVISOR_MAP_READ`** · `packages/agent-factory/src/actions/map-tools.ts:320` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_MAP_READ: MapTool<ReadParams, MapLocation>
```

A supervisor session's read-only `map_read`: no plan, so nothing is logged.

<a id="interface-mapLocation"></a>

**`mapLocation`** · `packages/agent-factory/src/actions/map-tools.ts:57-59` · function · ×1 files · ×1 uses

```ts
export async function mapLocation(cwd: string, commit: string): Promise<MapLocation>
```

<a id="interface-MAP_TOOLS"></a>

**`MAP_TOOLS`** · `packages/agent-factory/src/actions/map-tools.ts:45` · constant · ×0 files · ×0 uses

```ts
export const MAP_TOOLS
```

<a id="interface-MapAgent"></a>

**`MapAgent`** · `packages/agent-factory/src/actions/map-tools.ts:49` · type · ×0 files · ×0 uses

```ts
export type MapAgent
```

Who calls the map tools: its role, the author its writes name, its plan (null: none) and pi session.

<a id="interface-MapLocation"></a>

**`MapLocation`** · `packages/agent-factory/src/actions/map-tools.ts:52` · type · ×0 files · ×0 uses

```ts
export type MapLocation
```

The map's store, a checkout of its repository and the commit pages are read at and writes checked against.
