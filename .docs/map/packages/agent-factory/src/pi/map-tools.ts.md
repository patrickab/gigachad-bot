# `packages/agent-factory/src/pi/map-tools.ts`

The tools with which agents read and write the repository's map of directory overviews and file notes

The map is a stored description of what each directory and file is for, so agents need not explore the code again every time. These tools give agents access to it, tie each write to the agent that made it, and log how the map is used so its worth can be measured.

Consumes:
- The memory-store package's repo map: views, writes, staleness checks and the reader and writer rules, embedded unchanged
- From its caller: the map store, commit, author, plan and session, asked at every call

Provides:
- `map_read` and `map_write` for Pi sessions, and Pi-free specifications of both for the agent tool table
- A supervisor's read-only `map_read` on its checkout at HEAD, which logs nothing
- Map-use log lines for directory reads and for writes, those the map refuses included, when the agent's plan has a store; a call that fits no mode logs nothing
- A scout's accepted writes in its written log

Invariants:
- Store, commit and author never come from the model
- A `map_write` call must carry the fields of exactly one mode, else nothing is written
- A caller with a list of writable directories is refused any other directory's overview; file notes are not limited by it
- In a batch a refused note blocks no other, and answer and map-use lines keep the given order

Facts:
- Notes are checked against the working tree, while views are read at the context's commit
- A batch is checked against one read of the working tree; when that read fails, the call is an error and every note is logged as refused
- A batch is refused as a whole, with nothing logged, when it is empty, too long or names a file twice
- A batch with refused notes is not an error result: the refusals stand in its text and details
- A batch's map-use lines are recorded together after all its notes are written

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
| [`mapToolContext`](#interface-mapToolContext) | function | ×2 | ×4 | The map context of the repository `cwd` is a checkout of, at `commit`. | `packages/agent-factory/src/pi/map-tools.ts:65-67` |
| [`registerSupervisorMapRead`](#interface-registerSupervisorMapRead) | function | ×2 | ×2 | A supervisor session's read-only `map_read`: the repository its cwd is a checkout of, at HEAD; no plan, so nothing is… | `packages/agent-factory/src/pi/map-tools.ts:366-368` |
| [`MAP_TOOL_SPECS`](#interface-MAP_TOOL_SPECS) | constant | ×1 | ×2 | The map tools on a full context, Pi-free: the agent tool table (`agent-tools.ts`) serves them too. | `packages/agent-factory/src/pi/map-tools.ts:330-351` |
| [`MapTool`](#interface-MapTool) | type | ×1 | ×1 |  | `packages/agent-factory/src/pi/map-tools.ts:78` |
| [`MapToolContext`](#interface-MapToolContext) | type | ×1 | ×6 | `writes`: the only directories `map_write` may write (a scout's); `scoutDir`: where its writes are recorded. | `packages/agent-factory/src/pi/map-tools.ts:58` |
| [`registerMapTools`](#interface-registerMapTools) | function | ×1 | ×1 | Registers the map tools `names`; `context` is asked at every call. | `packages/agent-factory/src/pi/map-tools.ts:359-361` |
| [`MAP_TOOLS`](#interface-MAP_TOOLS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/map-tools.ts:48` |
| [`MapAgent`](#interface-MapAgent) | type | ×0 | ×0 | Who calls the map tools: its role, the author its writes name, its plan (null: none) and pi session. | `packages/agent-factory/src/pi/map-tools.ts:52` |
| [`MapToolName`](#interface-MapToolName) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/map-tools.ts:49` |

<a id="interface-mapToolContext"></a>

**`mapToolContext`** · `packages/agent-factory/src/pi/map-tools.ts:65-67` · function · ×2 files · ×4 uses

```ts
export async function mapToolContext(cwd: string, commit: string, agent: MapAgent): Promise<MapToolContext>
```

The map context of the repository `cwd` is a checkout of, at `commit`.

<a id="interface-registerSupervisorMapRead"></a>

**`registerSupervisorMapRead`** · `packages/agent-factory/src/pi/map-tools.ts:366-368` · function · ×2 files · ×2 uses

```ts
export function registerSupervisorMapRead(pi: ExtensionAPI, exposure: ToolExposure = "direct"): void
```

A supervisor session's read-only `map_read`: the repository its cwd is a checkout of, at HEAD; no plan, so nothing is logged.

<a id="interface-MAP_TOOL_SPECS"></a>

**`MAP_TOOL_SPECS`** · `packages/agent-factory/src/pi/map-tools.ts:330-351` · constant · ×1 files · ×2 uses

```ts
export const MAP_TOOL_SPECS
```

The map tools on a full context, Pi-free: the agent tool table (`agent-tools.ts`) serves them too.

<a id="interface-MapTool"></a>

**`MapTool`** · `packages/agent-factory/src/pi/map-tools.ts:78` · type · ×1 files · ×1 uses

```ts
export type MapTool<Params, Context>
```

<a id="interface-MapToolContext"></a>

**`MapToolContext`** · `packages/agent-factory/src/pi/map-tools.ts:58` · type · ×1 files · ×6 uses

```ts
export type MapToolContext
```

`writes`: the only directories `map_write` may write (a scout's); `scoutDir`: where its writes are recorded.

<a id="interface-registerMapTools"></a>

**`registerMapTools`** · `packages/agent-factory/src/pi/map-tools.ts:359-361` · function · ×1 files · ×1 uses

```ts
export function registerMapTools(pi: ExtensionAPI, names: readonly MapToolName[], context: MapContextOf): void
```

Registers the map tools `names`; `context` is asked at every call.

<a id="interface-MAP_TOOLS"></a>

**`MAP_TOOLS`** · `packages/agent-factory/src/pi/map-tools.ts:48` · constant · ×0 files · ×0 uses

```ts
export const MAP_TOOLS
```

<a id="interface-MapAgent"></a>

**`MapAgent`** · `packages/agent-factory/src/pi/map-tools.ts:52` · type · ×0 files · ×0 uses

```ts
export type MapAgent
```

Who calls the map tools: its role, the author its writes name, its plan (null: none) and pi session.

<a id="interface-MapToolName"></a>

**`MapToolName`** · `packages/agent-factory/src/pi/map-tools.ts:49` · type · ×0 files · ×0 uses

```ts
export type MapToolName
```
