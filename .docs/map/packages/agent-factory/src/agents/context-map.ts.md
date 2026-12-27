# `packages/agent-factory/src/agents/context-map.ts`

Renders the parts of the repository map that go into an agent's first context, chosen by its goal or its files.

Agents start with an index of the repository and the overviews of the directories their work concerns, so they need not explore first. Goal-driven roles (orchestrator, architect, planner) get the directories their goal text names; task-driven roles (coder, documenter, reviewer, scout) get those of their task's paths. It also answers what a role's launch would see of the map, for inspection.

Consumes:
- The repository map read at a given commit or HEAD: its directories alone for task roles, the whole map for goal roles
- The owner's note-writing instructions, read apart from the map

Provides:
- The map inputs of a launch context, with the list of overviews delivered for the map-use log
- Whether a goal names any mapped directory, which the choice of the orchestrator's model tier depends on

Invariants:
- An unreadable map or unreadable instructions never fail a launch: the part names the error
- The text for an unreadable map names no tool: not every role can read the map with one
- The inspection view must render through the same functions as the real launch parts, and list only parts its role is launched with
- Deciding whether a goal names a directory uses the same rule as choosing the views
- Each launch part reads the map once; index and views are projected from that one read, so they always agree

Facts:
- A task map always carries the owner's note-writing instructions, but of its receivers only the scout's role declares them, so the inspection view leaves them out
- The orchestrator's index lists directories only, as the one with files is too large for a system prompt paid on every call; architect and planner keep the index with files
- The inspection view's orchestrator role shows the index without files, so it does not show what the architect's index holds
- In a goal only tokens holding a `/` count as paths, so a top-level directory named without a slash is not found
- A task path that does not exist yet falls back to its nearest mapped ancestor; a task without paths gets the root
- A malformed note log makes the map unreadable for goal roles only: the directories read of task roles opens no note log
- The index alone is not counted as a delivery in the map-use log

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](map-use.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-map.ts`](../actions/actions-map.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](../plan/planner.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`deliveredUses`](#interface-deliveredUses) | function | ×5 | ×5 | The `delivered` lines of a launch context's map, for `recordMapUse`. | `packages/agent-factory/src/agents/context-map.ts:48-50` |
| [`taskMap`](#interface-taskMap) | function | ×4 | ×4 | The map of a task's `paths` (repository-relative files or directories; none = the root): the index of directories and… | `packages/agent-factory/src/agents/context-map.ts:101-105` |
| [`DeliveredOverview`](#interface-DeliveredOverview) | type | ×2 | ×2 |  | `packages/agent-factory/src/agents/context-map.ts:41` |
| [`goalMapWithFiles`](#interface-goalMapWithFiles) | function | ×2 | ×2 | `goalMap` with an index that lists every directory's files. | `packages/agent-factory/src/agents/context-map.ts:199-201` |
| [`MapContext`](#interface-MapContext) | type | ×1 | ×2 | The map parts of a launch context and the overviews they hold. | `packages/agent-factory/src/agents/context-map.ts:43` |
| [`agentMapView`](#interface-agentMapView) | function | ×1 | ×1 | What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: the index of directories) and… | `packages/agent-factory/src/agents/context-map.ts:137-161` |
| [`goalMap`](#interface-goalMap) | function | ×1 | ×1 | The map of a goal: the index of directories and the `full` views of the directories the goal names (`goalDirectories`). | `packages/agent-factory/src/agents/context-map.ts:194-196` |
| [`goalNamesMapDirectory`](#interface-goalNamesMapDirectory) | function | ×1 | ×1 | Whether `goal` names a file or directory of the map, so `goalMap` gives it views to start from; false when the map… | `packages/agent-factory/src/agents/context-map.ts:207-214` |

<a id="interface-deliveredUses"></a>

**`deliveredUses`** · `packages/agent-factory/src/agents/context-map.ts:48-50` · function · ×5 files · ×5 uses

```ts
export function deliveredUses(delivered: readonly DeliveredOverview[], role: AgentRole, session: string): MapUse[]
```

The `delivered` lines of a launch context's map, for `recordMapUse`.

<a id="interface-taskMap"></a>

**`taskMap`** · `packages/agent-factory/src/agents/context-map.ts:101-105` · function · ×4 files · ×4 uses

```ts
export async function taskMap(dir: string, paths: readonly string[], commit?: string): Promise<MapContext>
```

The map of a task's `paths` (repository-relative files or directories; none = the root): the index of directories
and the `description` views of the task's directories; and the writer instructions.
- A path's directory: itself when it ends in `/` or is a directory, else its dirname; then its nearest ancestor that
  is a directory of the map, so a folder the task creates counts as its existing parent

<a id="interface-DeliveredOverview"></a>

**`DeliveredOverview`** · `packages/agent-factory/src/agents/context-map.ts:41` · type · ×2 files · ×2 uses

```ts
export type DeliveredOverview
```

<a id="interface-goalMapWithFiles"></a>

**`goalMapWithFiles`** · `packages/agent-factory/src/agents/context-map.ts:199-201` · function · ×2 files · ×2 uses

```ts
export function goalMapWithFiles(dir: string, goal: string, commit?: string): Promise<MapContext>
```

`goalMap` with an index that lists every directory's files.

<a id="interface-MapContext"></a>

**`MapContext`** · `packages/agent-factory/src/agents/context-map.ts:43` · type · ×1 files · ×2 uses

```ts
export type MapContext
```

The map parts of a launch context and the overviews they hold.

<a id="interface-agentMapView"></a>

**`agentMapView`** · `packages/agent-factory/src/agents/context-map.ts:137-161` · function · ×1 files · ×1 uses

```ts
export async function agentMapView(dir: string, role: MapViewRole): Promise<MapAgentView>
```

What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: the index of
directories) and one part per directory a goal or task may name
(`on-demand`: its view at the role's detail), each rendered exactly as `goalMap` and `taskMap` render it.
- A map that cannot be read answers no parts and a `note` naming the error

<a id="interface-goalMap"></a>

**`goalMap`** · `packages/agent-factory/src/agents/context-map.ts:194-196` · function · ×1 files · ×1 uses

```ts
export function goalMap(dir: string, goal: string, commit?: string): Promise<MapContext>
```

The map of a goal: the index of directories and the `full` views of the directories the goal names (`goalDirectories`).

<a id="interface-goalNamesMapDirectory"></a>

**`goalNamesMapDirectory`** · `packages/agent-factory/src/agents/context-map.ts:207-214` · function · ×1 files · ×1 uses

```ts
export async function goalNamesMapDirectory(dir: string, goal: string, commit?: string): Promise<boolean>
```

Whether `goal` names a file or directory of the map, so `goalMap` gives it views to start from; false when the map
cannot be read, as `goalMap` then gives none.
