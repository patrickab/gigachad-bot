# `packages/agent-factory/src/views/tree-input.ts`

The factory tree's input (`treeInput`, contract wave-metrics-specification-40/assembly): the one assembly of…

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
- [`packages/agent-factory/src/views/wave-answers.ts`](wave-answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`noticeInputs`](#interface-noticeInputs) | function | ×1 | ×1 | What notifications (`notify.ts`) judge for the Pi session `origin` of the repository `repo` (null: none), and its… | `packages/agent-factory/src/views/tree-input.ts:84-106` |
| [`taskAgents`](#interface-taskAgents) | function | ×1 | ×1 | The agents of a task outside a wave: its coder and its scouts. | `packages/agent-factory/src/views/tree-input.ts:39-43` |
| [`treeInput`](#interface-treeInput) | function | ×1 | ×1 | The tree's input over a listing's wave `looks`. With `origin` its agents outside waves and its brainstorm join; with… | `packages/agent-factory/src/views/tree-input.ts:51-65` |
| [`sessionAgents`](#interface-sessionAgents) | function | ×0 | ×0 | The agents of the Pi session `origin` that belong to no wave, by `started`: per task it started outside a wave the… | `packages/agent-factory/src/views/tree-input.ts:30-36` |

<a id="interface-noticeInputs"></a>

**`noticeInputs`** · `packages/agent-factory/src/views/tree-input.ts:84-106` · function · ×1 files · ×1 uses

```ts
export async function noticeInputs(
  origin: string,
  skip: { tasks?: ReadonlySet<string>; waves?: ReadonlySet<string>; peers?: ReadonlySet<string> } = {},
  repo: string | null = null,
): Promise<{ tasks: TaskView[]; waves: WaveLook[]; tree: TreeInput; settled: string[]; peers: { tasks: TaskView[]; waves: WaveFile[] } }>
```

What notifications (`notify.ts`) judge for the Pi session `origin` of the repository `repo` (null: none), and its
tree's input as `waves.list {origin}` builds it (`treeInput`). Its own work is what it started and declared, and the
origin-less plan waves of `repo` with their tasks (`reportsTo`). Only those records are read; the ids in `skip` not
even those (the notifier's finished, delivered ones).
- `tasks`, `waves`: the views of its tasks and the looks of its waves in `listWaves()`'s default scope, a wave with
  whether it builds stuck and its log
- `tree`: those looks; a final wave out of the scope comes as its kept fold. `settled`: the waves in `skip.waves` still
  in the scope, whose looks the caller keeps and adds to the tree
- `peers`: the other sessions' work on the repositories of its own, the tasks in `skip.peers` (final when read before) left out

<a id="interface-taskAgents"></a>

**`taskAgents`** · `packages/agent-factory/src/views/tree-input.ts:39-43` · function · ×1 files · ×1 uses

```ts
export async function taskAgents(record: TaskRecord): Promise<AgentRow[]>
```

The agents of a task outside a wave: its coder and its scouts.

<a id="interface-treeInput"></a>

**`treeInput`** · `packages/agent-factory/src/views/tree-input.ts:51-65` · function · ×1 files · ×1 uses

```ts
export async function treeInput(
  looks: WaveLook[],
  { origin, repo, ended: endedScope, window, settled = [] }: { origin?: string; repo?: string; ended?: { shownIds: ReadonlySet<string>; filter: { repo?: string; tag?: string } }; window: TreeInput["window"]; settled?: readonly { plan: string | null }[] },
): Promise<TreeInput>
```

The tree's input over a listing's wave `looks`. With `origin` its agents outside waves and its brainstorm join; with
`ended` too, its final waves outside `ended.shownIds` narrowed by `ended.filter` join as their kept folds
(`sessionEndedFolds`). `settled`: the waves the caller adds from looks of its own (the notifier's final, delivered
ones): their plans join. `repo`, a primary checkout: its open workspaces join, every open one without it.

<a id="interface-sessionAgents"></a>

**`sessionAgents`** · `packages/agent-factory/src/views/tree-input.ts:30-36` · function · ×0 files · ×0 uses

```ts
export async function sessionAgents(origin: string): Promise<AgentRow[]>
```

The agents of the Pi session `origin` that belong to no wave, by `started`: per task it started outside a wave the
coder and the task's scouts; the scouts the session sent itself.
