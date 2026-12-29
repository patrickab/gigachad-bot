# `packages/agent-factory/src/agents/context-map.ts`

Renders the parts of the repository map that go into an agent's first context, chosen by its goal or its files.

Agents start with an index of the repository and views of the directories their work concerns, so they need not explore first. Goal-driven roles (orchestrator, architect, planner) get the directories their goal text names and, where it names findings (reported problems), those their evidence lies in; task-driven roles (coder, documenter, reviewer, scout) get those of their task's paths. It also answers what an orchestrator's or coder's launch would see of the map, for inspection.

Consumes:
- The repository map read at a given commit or HEAD: its directories alone for task roles, the whole map for goal roles
- The exploration findings a goal names by number, for the files of their evidence: from the findings log the goal names, else from those reported in the repository
- The owner's note-writing instructions, read apart from the map

Provides:
- The map inputs of a launch context, with the list of overviews delivered for the map-use log
- For a goal naming findings with file evidence, short (`description`) views of the directories named outside its Constraints sections, then of the evidence's directories, those with most findings first, within 6000 estimated tokens
- For any other goal, `full` views of the directories named outside Constraints and `description` views of those named only there, without a token budget
- The `full` views of a goal map hold the directories' interface lists unless the caller leaves them out, as the orchestrator does, which does not work on the code
- A task map shows the existing overview of each directory the caller names as writable whole, with version and stale reasons, so its reader can write it without reading it first
- Whether a goal names any mapped directory, which the choice of the orchestrator's model tier depends on

Invariants:
- An unreadable map or unreadable instructions never fail a launch: the part names the error
- An unreadable findings log never fails a launch: the goal is treated as naming no findings
- The text for an unreadable map names no tool: not every role can read the map with one
- The inspection view renders through the same renderers as the launch parts, and lists only parts its role is launched with
- Whether a goal names a directory is decided by the path rule that chooses the views, Constraints sections included
- Each launch part reads the map once; index and views are projected from that one read, so they always agree

Facts:
- The token budget drops the first view that exceeds it and all after it without notice, directories the goal names too
- Whether a goal names a directory ignores findings: a goal with findings and no path gets evidence views yet counts as naming none
- The inspection view shows the orchestrator `full` views of every directory without interface lists, so it differs from a launch on a goal with findings or with directories named only under Constraints
- A finding is named as `finding-<n>`, or as `finding` or `findings` followed by numbers on the same line; words ending in a colon may stand between if they hold no digit, `.`, `;` or line break
- Ranges are not read: in `findings 2-4` neither number names a finding
- The index in a launch context lists directories only, for goal roles and task roles alike
- A writable directory's overview is shown whole only where that directory is also one of the views chosen from the task's paths
- A task map carries the owner's note-writing instructions whenever there are any, but of its receivers only the scout's role declares them, so the inspection view leaves them out
- The inspection view knows the roles orchestrator and coder (`description` views)
- In a goal only tokens holding a `/` count as paths, so a top-level directory named without a slash is not found
- A task path that does not exist yet falls back to its nearest mapped ancestor; a task without paths gets the root
- A malformed note log makes the map unreadable for goal roles only: the directories read of task roles opens no note log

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
| [`deliveredUses`](#interface-deliveredUses) | function | ×5 | ×5 | The `delivered` lines of a launch context's map, for `recordMapUse`. | `packages/agent-factory/src/agents/context-map.ts:62-64` |
| [`taskMap`](#interface-taskMap) | function | ×4 | ×4 | The map of a task's `paths` (repository-relative files or directories; none = the root): the index of directories and… | `packages/agent-factory/src/agents/context-map.ts:135-139` |
| [`goalMap`](#interface-goalMap) | function | ×3 | ×3 | The map of a goal: the index of directories and the views the goal starts from (`goalViews`). | `packages/agent-factory/src/agents/context-map.ts:280-290` |
| [`DeliveredOverview`](#interface-DeliveredOverview) | type | ×2 | ×2 |  | `packages/agent-factory/src/agents/context-map.ts:47` |
| [`MapContext`](#interface-MapContext) | type | ×1 | ×2 | The map parts of a launch context and the overviews they hold. | `packages/agent-factory/src/agents/context-map.ts:49` |
| [`agentMapView`](#interface-agentMapView) | function | ×1 | ×1 | What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: the index of directories) and… | `packages/agent-factory/src/agents/context-map.ts:176-200` |
| [`goalNamesMapDirectory`](#interface-goalNamesMapDirectory) | function | ×1 | ×1 | Whether `goal` names a file or directory of the map, so `goalMap` gives it views to start from; false when the map… | `packages/agent-factory/src/agents/context-map.ts:296-303` |

<a id="interface-deliveredUses"></a>

**`deliveredUses`** · `packages/agent-factory/src/agents/context-map.ts:62-64` · function · ×5 files · ×5 uses

```ts
export function deliveredUses(delivered: readonly DeliveredOverview[], role: AgentRole, session: string): MapUse[]
```

The `delivered` lines of a launch context's map, for `recordMapUse`.

<a id="interface-taskMap"></a>

**`taskMap`** · `packages/agent-factory/src/agents/context-map.ts:135-139` · function · ×4 files · ×4 uses

```ts
export async function taskMap(dir: string, paths: readonly string[], commit?: string, writableDirectories: readonly DirectoryPath[] = []): Promise<MapContext>
```

The map of a task's `paths` (repository-relative files or directories; none = the root): the index of directories
and the `description` views of the task's directories; and the writer instructions.
- A path's directory: itself when it ends in `/` or is a directory, else its dirname; then its nearest ancestor that
  is a directory of the map, so a folder the task creates counts as its existing parent
- `writableDirectories` (a scout's): their overviews are shown whole, with version and stale reasons

<a id="interface-goalMap"></a>

**`goalMap`** · `packages/agent-factory/src/agents/context-map.ts:280-290` · function · ×3 files · ×3 uses

```ts
export async function goalMap(dir: string, goal: string, commit?: string, { includesInterfaces = true } = {}): Promise<MapContext>
```

The map of a goal: the index of directories and the views the goal starts from (`goalViews`).
- `includesInterfaces: false` leaves the interface lists out of the views, for an agent that does not work on the code

<a id="interface-DeliveredOverview"></a>

**`DeliveredOverview`** · `packages/agent-factory/src/agents/context-map.ts:47` · type · ×2 files · ×2 uses

```ts
export type DeliveredOverview
```

<a id="interface-MapContext"></a>

**`MapContext`** · `packages/agent-factory/src/agents/context-map.ts:49` · type · ×1 files · ×2 uses

```ts
export type MapContext
```

The map parts of a launch context and the overviews they hold.

<a id="interface-agentMapView"></a>

**`agentMapView`** · `packages/agent-factory/src/agents/context-map.ts:176-200` · function · ×1 files · ×1 uses

```ts
export async function agentMapView(dir: string, role: MapViewRole): Promise<MapAgentView>
```

What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: the index of
directories) and one part per directory a goal or task may name
(`on-demand`: its view at the role's detail), each rendered exactly as `taskMap` and, for a goal without findings,
`goalMap` render it.
- A map that cannot be read answers no parts and a `note` naming the error

<a id="interface-goalNamesMapDirectory"></a>

**`goalNamesMapDirectory`** · `packages/agent-factory/src/agents/context-map.ts:296-303` · function · ×1 files · ×1 uses

```ts
export async function goalNamesMapDirectory(dir: string, goal: string, commit?: string): Promise<boolean>
```

Whether `goal` names a file or directory of the map, so `goalMap` gives it views to start from; false when the map
cannot be read, as `goalMap` then gives none.
