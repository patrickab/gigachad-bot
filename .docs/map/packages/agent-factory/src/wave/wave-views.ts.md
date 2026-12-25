# `packages/agent-factory/src/wave/wave-views.ts`

Builds what clients see of a wave: its stage, tasks, agents, cost, allowed actions and whether it needs attention.

A wave's log alone does not say whether its runner lives, what its tasks are doing or what its agents spent. This file joins those sources into one picture, which the user interface, the notifier and the wait action read, so they agree on when a wave rests or needs the supervisor; the runner's steps read their tasks' states from it but decide themselves when to rest.

Consumes:
- The wave's folded state, its task records and sessions, and its scouts
- The open waves, for which of them wait for this wave and block its removal
- Agent records, the only source for which sessions belong to an orchestrator, reviewer or scout; a task's agent has the session its task record names
- The runner's lock, for whether the wave runs or starts
- The core budget and the pi-slot queue, for what the wave's runner waits for

Provides:
- One definition of a wave at rest and of a wave that needs the supervisor
- One row builder for every kind of agent, so all listings show the same figures
- Which of waves.add, waves.retry, waves.cancel and waves.remove the wave allows now

Invariants:
- The runner's liveness is read before the log: the other order would show a wave that just merged as interrupted
- A lock held before its runner has it keeps a wave from counting as interrupted, since it is starting; it does not count as running yet, and a queued wave is judged without it
- The allowed actions repeat the own checks of adding, cancelling and removing and must change together with them; retrying asks this list itself
- Waves handed to a look must include every open one: a missing open wave that waits for the looked-at wave would let it show as removable
- Nothing above wave/ is imported; answers that join plans, brainstorms and the tree live in src/views/

Facts:
- The client's view is the folded state minus the fields named one by one in lookWave: a new field of that state reaches clients unless it is added there
- A started task whose record was removed or is invalid counts as cancelled and its usage as unknown, not zero
- A queued wave that can still start does not rest, unless it counts as interrupted because no runner is left to poke it: the runner of a wave it waits for pokes it once that wave's tasks are merged into its branch
- The reviewer is one agent over all its sessions: its usage is summed, its context is that of the session launched last
- Wave listings pass in the waves they already read, else each look reads the open ones again; a final wave that the looked-at wave names in `after` is read by its id when the list lacks it
- Task records are read by the ids the wave names, never all
- A task listing hands in the waves its caller read already; any other wave is read once however many of its tasks are listed

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](wave-wait.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lookWave`](#interface-lookWave) | function | ×18 | ×28 | The wave `id` as clients see it: its fold, its tasks' states and usage, whether its runner lives, its agents and runs.… | `packages/agent-factory/src/wave/wave-views.ts:168-229` |
| [`waveTaskViews`](#interface-waveTaskViews) | function | ×11 | ×14 | The looks of the wave's started tasks by key (`taskLook`), with their views and wall time by state as maps of their… | `packages/agent-factory/src/wave/wave-views.ts:69-92` |
| [`WaveLook`](#interface-WaveLook) | type | ×8 | ×18 | A wave's view and the log it was folded from (a notice keys on it), its agents, when it left the queue and when it… | `packages/agent-factory/src/wave/wave-views.ts:131` |
| [`taskView`](#interface-taskView) | function | ×8 | ×18 |  | `packages/agent-factory/src/wave/wave-views.ts:42-44` |
| [`taskWave`](#interface-taskWave) | function | ×3 | ×5 | What the task's view reads of its wave (`TaskWave`): null outside one, `removed` when its wave is gone. `known`: the… | `packages/agent-factory/src/wave/wave-views.ts:30-40` |
| [`byStarted`](#interface-byStarted) | function | ×2 | ×2 |  | `packages/agent-factory/src/wave/wave-views.ts:159-161` |
| [`scoutAgentRow`](#interface-scoutAgentRow) | function | ×2 | ×3 |  | `packages/agent-factory/src/wave/wave-views.ts:329-335` |
| [`waveNeedsAttention`](#interface-waveNeedsAttention) | function | ×2 | ×2 | It waits for the supervisor (invariant 8): resting `blocked` or interrupted, or stuck (building, whether or not its… | `packages/agent-factory/src/wave/wave-views.ts:120-122` |
| [`wavesAfter`](#interface-wavesAfter) | function | ×2 | ×2 | The waves among `files` not final that name the wave `id` in `after`, started or not: a merge or a passed review pokes… | `packages/agent-factory/src/wave/wave-views.ts:98-100` |
| [`RunPlace`](#interface-RunPlace) | type | ×1 | ×2 | Where a run belongs (contract wave-metrics-specification-39/runs). | `packages/agent-factory/src/wave/wave-views.ts:152` |
| [`agentRow`](#interface-agentRow) | function | ×1 | ×1 | The one row builder of every agent, its run (`AgentRun`, contract `metrics`) included: `handle` (`&lt;type>:&lt;id>`, the… | `packages/agent-factory/src/wave/wave-views.ts:142-146` |
| [`coderRow`](#interface-coderRow) | function | ×1 | ×1 | A started task's agent (coder or documenter), named by its key: its own usage and its time in state `running`. | `packages/agent-factory/src/wave/wave-views.ts:323-327` |
| [`listedTasks`](#interface-listedTasks) | function | ×1 | ×2 | The listed views of `records`, each wave read once however many of its tasks are listed; one of `readWaves`, which the… | `packages/agent-factory/src/wave/wave-views.ts:50-59` |
| [`removalBlockers`](#interface-removalBlockers) | function | ×1 | ×1 | The waves after `fold` that keep it from being removed: those not started, and every one while it is not merged. | `packages/agent-factory/src/wave/wave-views.ts:103-105` |
| [`sessionPart`](#interface-sessionPart) | constant | ×1 | ×1 | What a row takes from a session file it has: its own calls, a session without a call has zero usage. | `packages/agent-factory/src/wave/wave-views.ts:149` |
| [`waveLookRests`](#interface-waveLookRests) | function | ×1 | ×1 | No runner lives and nothing moves the wave on by itself: its stage is a resting one, it is interrupted, or it is stuck… | `packages/agent-factory/src/wave/wave-views.ts:112-114` |
| [`ListedTask`](#interface-ListedTask) | type | ×0 | ×0 | A task in a listing: its view without the texts and histories that grow with its rounds; `tasks.get` answers those. | `packages/agent-factory/src/wave/wave-views.ts:47` |

<a id="interface-lookWave"></a>

**`lookWave`** · `packages/agent-factory/src/wave/wave-views.ts:168-229` · function · ×18 files · ×28 uses

```ts
export async function lookWave(id: string, known?: readonly WaveFile[]): Promise<WaveLook>
```

The wave `id` as clients see it: its fold, its tasks' states and usage, whether its runner lives, its agents and
runs. `known`: waves read already, every open one among them (else the open ones are read). Final ones are not needed:
they neither wait for this wave nor block its removal, and `afterLook` reads each wave it misses there.

<a id="interface-waveTaskViews"></a>

**`waveTaskViews`** · `packages/agent-factory/src/wave/wave-views.ts:69-92` · function · ×11 files · ×14 uses

```ts
export async function waveTaskViews(
  fold: WaveFold,
): Promise<{ states: TaskStates; looks: Map<string, TaskLook>; views: Map<string, TaskView>; spents: Map<string, Spent<State | "gates">["ms"]>; missing: WaveFold["tasks"] }>
```

The looks of the wave's started tasks by key (`taskLook`), with their views and wall time by state as maps of their
own. A started task whose record is gone (removed) or invalid counts as `cancelled`, it never finishes, and is listed in
`missing`: its agent's usage is unknown.

<a id="interface-WaveLook"></a>

**`WaveLook`** · `packages/agent-factory/src/wave/wave-views.ts:131` · type · ×8 files · ×18 uses

```ts
export type WaveLook
```

A wave's view and the log it was folded from (a notice keys on it), its agents, when it left the queue and when it
reached its final stage. `orchestrator`: its session read once for the look, null before its first turn. `runs`: its
agents' runs and the unknown runs of tasks whose record is gone; `unknown`: the runs of unknown usage. `taskLooks`:
its started tasks' looks by key. `lastFacts`: the time of the last fact its records hold of each agent's run, by
handle (`waveLastFacts`); an agent without one is absent.

<a id="interface-taskView"></a>

**`taskView`** · `packages/agent-factory/src/wave/wave-views.ts:42-44` · function · ×8 files · ×18 uses

```ts
export async function taskView(record: TaskRecord): Promise<TaskView>
```

<a id="interface-taskWave"></a>

**`taskWave`** · `packages/agent-factory/src/wave/wave-views.ts:30-40` · function · ×3 files · ×5 uses

```ts
export async function taskWave(record: TaskRecord, known?: WaveFold): Promise<TaskWave>
```

What the task's view reads of its wave (`TaskWave`): null outside one, `removed` when its wave is gone. `known`: the
fold the caller read already (`waveTaskViews`).

<a id="interface-byStarted"></a>

**`byStarted`** · `packages/agent-factory/src/wave/wave-views.ts:159-161` · function · ×2 files · ×2 uses

```ts
export function byStarted<Row extends AgentRow>(rows: Row[]): Row[]
```

<a id="interface-scoutAgentRow"></a>

**`scoutAgentRow`** · `packages/agent-factory/src/wave/wave-views.ts:329-335` · function · ×2 files · ×3 uses

```ts
export function scoutAgentRow({ view, usage, context, firstTurn, sessionIds }: ScoutRead, place: RunPlace, tag: string | null): AgentRow
```

<a id="interface-waveNeedsAttention"></a>

**`waveNeedsAttention`** · `packages/agent-factory/src/wave/wave-views.ts:120-122` · function · ×2 files · ×2 uses

```ts
export function waveNeedsAttention(look: { view: WaveView }): boolean
```

It waits for the supervisor (invariant 8): resting `blocked` or interrupted, or stuck
(building, whether or not its runner has rested yet, or queued after a cancelled wave).

<a id="interface-wavesAfter"></a>

**`wavesAfter`** · `packages/agent-factory/src/wave/wave-views.ts:98-100` · function · ×2 files · ×2 uses

```ts
export function wavesAfter(id: string, files: readonly WaveFile[]): WaveFold[]
```

The waves among `files` not final that name the wave `id` in `after`, started or not: a merge or a passed review
pokes them, a cancel makes those not started never start, and the wave is not removed under them.

<a id="interface-RunPlace"></a>

**`RunPlace`** · `packages/agent-factory/src/wave/wave-views.ts:152` · type · ×1 files · ×2 uses

```ts
export type RunPlace
```

Where a run belongs (contract wave-metrics-specification-39/runs).

<a id="interface-agentRow"></a>

**`agentRow`** · `packages/agent-factory/src/wave/wave-views.ts:142-146` · function · ×1 files · ×1 uses

```ts
export function agentRow(handle: string, caller: CallerPart, sessions: SessionPart): AgentRow
```

The one row builder of every agent, its run (`AgentRun`, contract `metrics`) included: `handle` (`<type>:<id>`, the
handle of its agent records) names it and its type; `cacheHit` from its usage.

<a id="interface-coderRow"></a>

**`coderRow`** · `packages/agent-factory/src/wave/wave-views.ts:323-327` · function · ×1 files · ×1 uses

```ts
export function coderRow(key: string, { view, ownUsage, firstTurnUsage, spent }: TaskLook, place: RunPlace, tag: string | null): AgentRow
```

A started task's agent (coder or documenter), named by its key: its own usage and its time in state `running`.

<a id="interface-listedTasks"></a>

**`listedTasks`** · `packages/agent-factory/src/wave/wave-views.ts:50-59` · function · ×1 files · ×2 uses

```ts
export async function listedTasks(records: readonly TaskRecord[], readWaves: readonly WaveFile[] = []): Promise<ListedTask[]>
```

The listed views of `records`, each wave read once however many of its tasks are listed; one of `readWaves`, which the caller read already, not again.

<a id="interface-removalBlockers"></a>

**`removalBlockers`** · `packages/agent-factory/src/wave/wave-views.ts:103-105` · function · ×1 files · ×1 uses

```ts
export function removalBlockers(fold: WaveFold, files: readonly WaveFile[]): WaveFold[]
```

The waves after `fold` that keep it from being removed: those not started, and every one while it is not merged.

<a id="interface-sessionPart"></a>

**`sessionPart`** · `packages/agent-factory/src/wave/wave-views.ts:149` · constant · ×1 files · ×1 uses

```ts
export const sessionPart
```

What a row takes from a session file it has: its own calls, a session without a call has zero usage.

<a id="interface-waveLookRests"></a>

**`waveLookRests`** · `packages/agent-factory/src/wave/wave-views.ts:112-114` · function · ×1 files · ×1 uses

```ts
export function waveLookRests({ view }: { view: WaveView }): boolean
```

No runner lives and nothing moves the wave on by itself: its stage is a resting one, it is interrupted, or it is
stuck (`stuckKeys`: tasks that can never start and nothing else running, where its runner rests too; or queued after
a cancelled wave). A queued wave that can still start does not rest: a merge of the waves it waits for starts it.

<a id="interface-ListedTask"></a>

**`ListedTask`** · `packages/agent-factory/src/wave/wave-views.ts:47` · type · ×0 files · ×0 uses

```ts
export type ListedTask
```

A task in a listing: its view without the texts and histories that grow with its rounds; `tasks.get` answers those.
