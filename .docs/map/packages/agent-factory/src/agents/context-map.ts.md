# `packages/agent-factory/src/agents/context-map.ts`

The map parts of a launch context, from the `repo-map` package's index and views, with the directories whose views they…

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
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/map-gaps.ts`](../task/map-gaps.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`deliveredUses`](#interface-deliveredUses) | function | ×5 | ×5 | The `delivered` lines of a launch context's map, for `recordMapUse`. | `packages/agent-factory/src/agents/context-map.ts:45-47` |
| [`taskMap`](#interface-taskMap) | function | ×4 | ×4 | The map of a task's `paths` (repository-relative files or directories; none = the root): the index of directories and… | `packages/agent-factory/src/agents/context-map.ts:99-103` |
| [`DeliveredOverview`](#interface-DeliveredOverview) | type | ×2 | ×2 |  | `packages/agent-factory/src/agents/context-map.ts:38` |
| [`goalMap`](#interface-goalMap) | function | ×2 | ×2 | The map of a goal: the index with files and the `full` views of the directories the goal names (`goalDirectories`). | `packages/agent-factory/src/agents/context-map.ts:180-188` |
| [`MapContext`](#interface-MapContext) | type | ×1 | ×2 | The map parts of a launch context and the overviews they hold. | `packages/agent-factory/src/agents/context-map.ts:40` |
| [`agentMapView`](#interface-agentMapView) | function | ×1 | ×1 | What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: goalMap's index with files, or… | `packages/agent-factory/src/agents/context-map.ts:136-156` |
| [`goalNamesMapDirectory`](#interface-goalNamesMapDirectory) | function | ×1 | ×1 | Whether `goal` names a file or directory of the map, so `goalMap` gives it views to start from; false when the map… | `packages/agent-factory/src/agents/context-map.ts:194-201` |
| [`pageOrNull`](#interface-pageOrNull) | function | ×1 | ×1 | The page of `directory`, null when it is no directory of the tree at the commit. | `packages/agent-factory/src/agents/context-map.ts:50-57` |

<a id="interface-deliveredUses"></a>

**`deliveredUses`** · `packages/agent-factory/src/agents/context-map.ts:45-47` · function · ×5 files · ×5 uses

```ts
export function deliveredUses(delivered: readonly DeliveredOverview[], role: AgentRole, session: string): MapUse[]
```

The `delivered` lines of a launch context's map, for `recordMapUse`.

<a id="interface-taskMap"></a>

**`taskMap`** · `packages/agent-factory/src/agents/context-map.ts:99-103` · function · ×4 files · ×4 uses

```ts
export async function taskMap(dir: string, paths: readonly string[], commit?: string): Promise<MapContext>
```

The map of a task's `paths` (repository-relative files or directories; none = the root): the index of directories
and the `description` views of the task's directories; and the writer instructions.
- A path's directory: itself when it ends in `/` or is a directory, else its dirname; then its nearest ancestor that
  is a directory of the map, so a folder the task creates counts as its existing parent

<a id="interface-DeliveredOverview"></a>

**`DeliveredOverview`** · `packages/agent-factory/src/agents/context-map.ts:38` · type · ×2 files · ×2 uses

```ts
export type DeliveredOverview
```

<a id="interface-goalMap"></a>

**`goalMap`** · `packages/agent-factory/src/agents/context-map.ts:180-188` · function · ×2 files · ×2 uses

```ts
export async function goalMap(dir: string, goal: string, commit?: string): Promise<MapContext>
```

The map of a goal: the index with files and the `full` views of the directories the goal names (`goalDirectories`).

<a id="interface-MapContext"></a>

**`MapContext`** · `packages/agent-factory/src/agents/context-map.ts:40` · type · ×1 files · ×2 uses

```ts
export type MapContext
```

The map parts of a launch context and the overviews they hold.

<a id="interface-agentMapView"></a>

**`agentMapView`** · `packages/agent-factory/src/agents/context-map.ts:136-156` · function · ×1 files · ×1 uses

```ts
export async function agentMapView(dir: string, role: MapViewRole): Promise<MapAgentView>
```

What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: goalMap's index with files,
or taskMap's index of directories and writer instructions) and one part per directory a goal or task may name
(`on-demand`: its view at the role's detail), each rendered exactly as `goalMap` and `taskMap` render it.
- A map that cannot be read answers no parts and a `note` naming the error

<a id="interface-goalNamesMapDirectory"></a>

**`goalNamesMapDirectory`** · `packages/agent-factory/src/agents/context-map.ts:194-201` · function · ×1 files · ×1 uses

```ts
export async function goalNamesMapDirectory(dir: string, goal: string, commit?: string): Promise<boolean>
```

Whether `goal` names a file or directory of the map, so `goalMap` gives it views to start from; false when the map
cannot be read, as `goalMap` then gives none.

<a id="interface-pageOrNull"></a>

**`pageOrNull`** · `packages/agent-factory/src/agents/context-map.ts:50-57` · function · ×1 files · ×1 uses

```ts
export async function pageOrNull(repositoryDir: string, directory: DirectoryPath, options: StoreOptions & { commit: string }): Promise<Page | null>
```

The page of `directory`, null when it is no directory of the tree at the commit.
