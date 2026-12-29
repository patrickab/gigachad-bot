# `packages/agent-factory/src/views/tree-input.ts`

Gathers from the factory's state everything the work tree and agents table show, and what notifications judge.

The Pi panel's work tree and the agents table, which the wave listing answers too, get their data from this one assembly, so both show the same agents. It reads waves, plans, tasks outside waves, scouts, workspaces and the session's brainstorm, and hands them on as plain input to the pure view model.

Consumes:
- Task, wave, plan, scout and workspace records of the factory
- The task index, which says whose a task is without reading its record
- Brainstorm plan records, which say which plan stores form one plan

Provides:
- The tree's input over a set of wave looks, optionally widened to all a session ever started
- Its part with only the agents and their runs, which the wave listing takes for the agents table and the session's cost: it reads no brainstorm log, map report, plan identity or workspace
- For the notifier: the session's own tasks and waves, other sessions' work on the same repositories and, only for a session that draws it, its tree input
- The open workspaces of a repository, or all of them
- The agent rows of a task outside a wave, built from a look the caller already has

Invariants:
- For the notifier and its panel a session's own work is what it started plus the plan waves declared without an origin in its repository; a wave listing by origin and the ended waves outside the listing's window take only what the session declared itself
- Every plan store of the waves, ended waves and plans gets an identity: the tree reads it without a check
- Waves settled by the notifier are not looked at again, but their plans still join the tree
- Looked and ended waves join the tree's input with only the fields its types name, because the input goes to the plugin as JSON on every look that draws

Facts:
- The notifier's look skips the records of tasks it already delivered, except, when it builds the tree, the session's own tasks outside waves: the tree still shows their agents
- An ended wave without a kept record is recomputed from its session files; when that fails it is reported as unknown instead of failing the listing
- The open waves are listed once for all the ended waves without a kept record, and not at all when each has one
- A plan store no brainstorm plan claims counts as a plan of its own
- Without a repository every open workspace joins, not only those of the session's repositories
- For the notifier a looked wave's tasks take their views from that look; any other task's wave is read at most once per look
- The brainstorm joins with its whole records
- A wave whose log this release cannot fold is left out with its tasks and named as unknown: whoever's it is when the listing chose it, outside the listing only when the session declared it or its origin is not known

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](view-rows.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](../wave/wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](view-fixtures.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](wave-answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`noticeInputs`](#interface-noticeInputs) | function | ×2 | ×2 | What notifications (`notify.ts`) judge for the Pi session `origin` of the repository `repo` (null: none), and with… | `packages/agent-factory/src/views/tree-input.ts:143-170` |
| [`namedOnce`](#interface-namedOnce) | function | ×1 | ×1 | `items` with each wave or agent named once: a listing and the session's folds both name an unreadable wave. | `packages/agent-factory/src/views/tree-input.ts:102-104` |
| [`openWorkspaces`](#interface-openWorkspaces) | function | ×1 | ×1 | The open workspaces of the primary checkout `repo`, every open one without it. | `packages/agent-factory/src/views/tree-input.ts:97-99` |
| [`runsInput`](#interface-runsInput) | function | ×1 | ×1 | The part of `treeInput` with every agent and its runs: enough for the agents table and the session's cost. Reads the… | `packages/agent-factory/src/views/tree-input.ts:89-94` |
| [`taskAgents`](#interface-taskAgents) | function | ×1 | ×1 | The agents of a task outside a wave, from its `look`: its coder and its scouts. | `packages/agent-factory/src/views/tree-input.ts:56-59` |
| [`treeInput`](#interface-treeInput) | function | ×1 | ×1 | The tree's input over a listing's wave `looks`. With `origin` its agents outside waves and its brainstorm join; with… | `packages/agent-factory/src/views/tree-input.ts:68-79` |
| [`sessionAgents`](#interface-sessionAgents) | function | ×0 | ×0 | The agents of the Pi session `origin` that belong to no wave, by `started`: per task it started outside a wave the… | `packages/agent-factory/src/views/tree-input.ts:37-44` |

<a id="interface-noticeInputs"></a>

**`noticeInputs`** · `packages/agent-factory/src/views/tree-input.ts:143-170` · function · ×2 files · ×2 uses

```ts
export async function noticeInputs(
  origin: string,
  skip: { tasks?: ReadonlySet<string>; waves?: ReadonlySet<string>; peers?: ReadonlySet<string> } = {},
  repo: string | null = null,
  hasTree = false,
): Promise<{ tasks: TaskView[]; waves: WaveLook[]; tree: TreeInput | null; settled: string[]; peers: { tasks: TaskView[]; waves: WaveFile[] } }>
```

What notifications (`notify.ts`) judge for the Pi session `origin` of the repository `repo` (null: none), and with
`hasTree` its tree's input (`treeInput`). Its own work is what it started and declared, and the
origin-less plan waves of `repo` with their tasks (`reportsTo`). Only those records and the peers' are read; the ids in
`skip` not even those (the notifier's finished, delivered ones), but for the session's tasks outside waves when
the tree shows their agents.
- `tasks`, `waves`: the views of its tasks and the looks of its waves in `listReadableWaves()`'s default scope, a wave with
  whether it builds stuck and its log
- `tree`: those looks; a final wave out of the scope comes as its kept fold; null without `hasTree`. `settled`: the waves in `skip.waves` still
  in the scope, whose looks the caller keeps and adds to the tree
- `peers`: the other sessions' work on the repositories of its own, the tasks in `skip.peers` (final when read before) left out

<a id="interface-namedOnce"></a>

**`namedOnce`** · `packages/agent-factory/src/views/tree-input.ts:102-104` · function · ×1 files · ×1 uses

```ts
export function namedOnce(items: readonly Unknown[]): Unknown[]
```

`items` with each wave or agent named once: a listing and the session's folds both name an unreadable wave.

<a id="interface-openWorkspaces"></a>

**`openWorkspaces`** · `packages/agent-factory/src/views/tree-input.ts:97-99` · function · ×1 files · ×1 uses

```ts
export async function openWorkspaces(repo: string | undefined): Promise<TreeInput["workspaces"]>
```

The open workspaces of the primary checkout `repo`, every open one without it.

<a id="interface-runsInput"></a>

**`runsInput`** · `packages/agent-factory/src/views/tree-input.ts:89-94` · function · ×1 files · ×1 uses

```ts
export async function runsInput(looks: readonly WaveLook[], { origin, ended: endedScope, window, settled = [], records }: RunsScope): Promise<RunsInput & Pick<TreeInput, "unknown">>
```

The part of `treeInput` with every agent and its runs: enough for the agents table and the session's cost. Reads the
session's agents outside waves, its ended waves' folds and the plan views; no brainstorm log, map report, plan identity or
workspace. `unknown`: the ended waves without a record.

<a id="interface-taskAgents"></a>

**`taskAgents`** · `packages/agent-factory/src/views/tree-input.ts:56-59` · function · ×1 files · ×1 uses

```ts
export function taskAgents(record: TaskRecord, look: TaskLook): AgentRow[]
```

The agents of a task outside a wave, from its `look`: its coder and its scouts.

<a id="interface-treeInput"></a>

**`treeInput`** · `packages/agent-factory/src/views/tree-input.ts:68-79` · function · ×1 files · ×1 uses

```ts
export async function treeInput(
  looks: WaveLook[],
  { origin, repo, ended: endedScope, window, settled = [], unreadable = [], records }: RunsScope & { repo?: string; unreadable?: readonly Unknown[] },
): Promise<TreeInput>
```

The tree's input over a listing's wave `looks`. With `origin` its agents outside waves and its brainstorm join; with
`ended` too, its final waves outside `ended.shownIds` narrowed by `ended.filter` join as their kept folds
(`sessionEndedFolds`). `settled`: the waves the caller adds from looks of its own (the notifier's final, delivered
ones): their plans join. `repo`, a primary checkout: its open workspaces join, every open one without it.
`unreadable`: the waves the listing left out, named in `unknown`. `records`: as `sessionAgents` takes them.

<a id="interface-sessionAgents"></a>

**`sessionAgents`** · `packages/agent-factory/src/views/tree-input.ts:37-44` · function · ×0 files · ×0 uses

```ts
export async function sessionAgents(origin: string, records?: readonly TaskRecord[]): Promise<AgentRow[]>
```

The agents of the Pi session `origin` that belong to no wave, by `started`: per task it started outside a wave the
coder and the task's scouts; the scouts the session sent itself. `records`: task records read already, those of the
session outside waves among them (else they are read).
