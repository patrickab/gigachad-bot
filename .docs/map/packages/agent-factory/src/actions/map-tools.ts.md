# `packages/agent-factory/src/actions/map-tools.ts`

The tools with which agents read and write the repository map, its notes on files and directory overviews

`map_read` and `map_write` sit over the `repo-map` package and add what the factory knows about the caller: which commit to read, who writes, what it may write and what to log. The agent tool table and the Pi extension serve them.

Consumes:
- The `repo-map` library for views, usage, address resolution, notes and overviews, including its reader and writer guidance
- The caller's context: map store, checkout, commit, role, author, plan, session and a scout's allowed directories
- The map-use log and a scout's written log

Provides:
- Both tool definitions for a full context, and a read-only `map_read` for supervisor sessions
- Views of directories, files or both in one call at a detail the caller must name (short, reduced, full), or who uses a file's exports (`usage`, files alone)
- Indexes without a detail: the whole repository or one directory's subtree, with or without files
- The map context of a task's coder, read and checked at a snapshot commit of its worktree
- Long answers in parts, the first stating the size of the whole and its largest views; a path or folder ID that is unknown, moved or ambiguous is answered in its own entry without failing the others

Invariants:
- Store, commit and author come from the caller's context, never from the model
- A `map_write` call names exactly one mode's fields, else nothing is written

Facts:
- With `writes` in the context, overviews of other directories are refused; notes are not limited by it
- The snapshot is needed because a coder never commits; an overview written against it is current once the same content merges
- A batch is refused whole when empty, over 150 entries or naming a file twice; otherwise one refused note blocks no other
- Every directory or file shown is logged as a read with its level, supervisor reads too; an index of directories alone logs nothing, and further parts of an answer log nothing
- Index reads of a directory missing from the index fall back to views, as it may hold tests

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/task/diff-pages.ts`](../task/diff-pages.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](../pi/map-tools.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAP_TOOL_SPECS`](#interface-MAP_TOOL_SPECS) | constant | ×2 | ×4 | The map tools on a full context, Pi-free: the agent tool table (`agent-tools.ts`) serves them too. | `packages/agent-factory/src/actions/map-tools.ts:413-434` |
| [`MapTool`](#interface-MapTool) | type | ×2 | ×2 |  | `packages/agent-factory/src/actions/map-tools.ts:94` |
| [`MapToolContext`](#interface-MapToolContext) | type | ×2 | ×7 | `writes`: the only directories `map_write` may write (a scout's); `scoutDir`: where its writes are recorded. | `packages/agent-factory/src/actions/map-tools.ts:73` |
| [`taskMapContext`](#interface-taskMapContext) | function | ×2 | ×3 | The map context of a task's coder, whose pi session `session` works in the worktree `cwd`. | `packages/agent-factory/src/actions/map-tools.ts:85-88` |
| [`MapToolName`](#interface-MapToolName) | type | ×1 | ×3 |  | `packages/agent-factory/src/actions/map-tools.ts:64` |
| [`SUPERVISOR_MAP_READ`](#interface-SUPERVISOR_MAP_READ) | constant | ×1 | ×1 | The read-only `map_read` of the supervisor session `session`, which works for no plan or run. | `packages/agent-factory/src/actions/map-tools.ts:437-440` |
| [`mapLocation`](#interface-mapLocation) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/map-tools.ts:75-77` |
| [`mapToolContext`](#interface-mapToolContext) | function | ×1 | ×3 | The map context of the repository `cwd` is a checkout of, at `commit`. | `packages/agent-factory/src/actions/map-tools.ts:80-82` |
| [`MAP_TOOLS`](#interface-MAP_TOOLS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/map-tools.ts:63` |
| [`MapAgent`](#interface-MapAgent) | type | ×0 | ×0 | Who calls the map tools: its role, the author its writes name, its plan (null: none) and pi session. | `packages/agent-factory/src/actions/map-tools.ts:67` |
| [`MapLocation`](#interface-MapLocation) | type | ×0 | ×0 | The map's store, a checkout of its repository and the commit pages are read at and writes checked against. | `packages/agent-factory/src/actions/map-tools.ts:70` |

<a id="interface-MAP_TOOL_SPECS"></a>

**`MAP_TOOL_SPECS`** · `packages/agent-factory/src/actions/map-tools.ts:413-434` · constant · ×2 files · ×4 uses

```ts
export const MAP_TOOL_SPECS
```

The map tools on a full context, Pi-free: the agent tool table (`agent-tools.ts`) serves them too.

<a id="interface-MapTool"></a>

**`MapTool`** · `packages/agent-factory/src/actions/map-tools.ts:94` · type · ×2 files · ×2 uses

```ts
export type MapTool<Params, Context>
```

<a id="interface-MapToolContext"></a>

**`MapToolContext`** · `packages/agent-factory/src/actions/map-tools.ts:73` · type · ×2 files · ×7 uses

```ts
export type MapToolContext
```

`writes`: the only directories `map_write` may write (a scout's); `scoutDir`: where its writes are recorded.

<a id="interface-taskMapContext"></a>

**`taskMapContext`** · `packages/agent-factory/src/actions/map-tools.ts:85-88` · function · ×2 files · ×3 uses

```ts
export async function taskMapContext({ id, role = "coder", plan }: TaskRecord, cwd: string, session: string): Promise<MapToolContext>
```

The map context of a task's coder, whose pi session `session` works in the worktree `cwd`.

<a id="interface-MapToolName"></a>

**`MapToolName`** · `packages/agent-factory/src/actions/map-tools.ts:64` · type · ×1 files · ×3 uses

```ts
export type MapToolName
```

<a id="interface-SUPERVISOR_MAP_READ"></a>

**`SUPERVISOR_MAP_READ`** · `packages/agent-factory/src/actions/map-tools.ts:437-440` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_MAP_READ: MapTool<ReadParams, MapLocation & { session: string }>
```

The read-only `map_read` of the supervisor session `session`, which works for no plan or run.

<a id="interface-mapLocation"></a>

**`mapLocation`** · `packages/agent-factory/src/actions/map-tools.ts:75-77` · function · ×1 files · ×1 uses

```ts
export async function mapLocation(cwd: string, commit: string): Promise<MapLocation>
```

<a id="interface-mapToolContext"></a>

**`mapToolContext`** · `packages/agent-factory/src/actions/map-tools.ts:80-82` · function · ×1 files · ×3 uses

```ts
export async function mapToolContext(cwd: string, commit: string, agent: MapAgent): Promise<MapToolContext>
```

The map context of the repository `cwd` is a checkout of, at `commit`.

<a id="interface-MAP_TOOLS"></a>

**`MAP_TOOLS`** · `packages/agent-factory/src/actions/map-tools.ts:63` · constant · ×0 files · ×0 uses

```ts
export const MAP_TOOLS
```

<a id="interface-MapAgent"></a>

**`MapAgent`** · `packages/agent-factory/src/actions/map-tools.ts:67` · type · ×0 files · ×0 uses

```ts
export type MapAgent
```

Who calls the map tools: its role, the author its writes name, its plan (null: none) and pi session.

<a id="interface-MapLocation"></a>

**`MapLocation`** · `packages/agent-factory/src/actions/map-tools.ts:70` · type · ×0 files · ×0 uses

```ts
export type MapLocation
```

The map's store, a checkout of its repository and the commit pages are read at and writes checked against.
