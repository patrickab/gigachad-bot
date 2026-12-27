# `src/frontend/features/factory/states.ts`

Decides which state a factory task shows, its colour and its column on the board

One place that turns the factory's recorded state into what the factory screens of desktop and phone show, so board, task screen and timeline agree. The words for each shown state come from the factory domain file, which the agent tab's factory views use too.

Consumes:
- The factory's task record: its state, round, usage, whether it was interrupted and whether a runner holds it
- The shared words for each shown state, which also tell a known state from an unknown one

Provides:
- Shown states beyond the factory's own: starting (no state yet), interrupted, and unknown for a state this frontend does not know
- The board columns and which states wait on the user or supervisor
- A one-line status of state and round
- A revision text of a task's row (state, round, time, runner, output) and of a wave's (stage, runner, attention, tasks' states, last review or merge, output): a detail is read again when its row's text changes

Invariants:
- Every shown state belongs to exactly one board column, or its tasks vanish from the board or show twice
- Interrupted wins over every state, also over none: a task whose runner died before its first state must not show as starting

Facts:
- Which commands a task accepts is not decided here: that comes from the factory with the task
- Old tasks can still store a state the factory has dropped, hence the unknown state in Working
- A task's dot pulses only while a runner holds the task, even in an active state

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](TaskTimeline.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/factory/taskBrief.ts`](taskBrief.ts.md)
- [`src/frontend/features/factory/taskReview.ts`](taskReview.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](useFactoryTasks.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](../mobile/factory/FactoryRows.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../mobile/factory/WaveScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`shownState`](#interface-shownState) | function | ×6 | ×11 | The state the screens show for `task`. | `src/frontend/features/factory/states.ts:17-20` |
| [`FINISHED_STATES`](#interface-FINISHED_STATES) | constant | ×4 | ×5 | States of a finished task: its diff no longer moves. | `src/frontend/features/factory/states.ts:46` |
| [`taskStatusLine`](#interface-taskStatusLine) | function | ×4 | ×4 | One-line status of a task: the shown state, the round once the first one started, and until when it waits for a rate… | `src/frontend/features/factory/states.ts:49-55` |
| [`statusTone`](#interface-statusTone) | function | ×3 | ×3 | Visual weight of a state: what is running, what is reviewed or merged, what waits on the user, what failed. | `src/frontend/features/factory/states.ts:58-65` |
| [`taskTone`](#interface-taskTone) | function | ×3 | ×3 | Tone of a task's dot: its state's, pulsing only while a runner holds the task. | `src/frontend/features/factory/states.ts:68-72` |
| [`WAITING_STATES`](#interface-WAITING_STATES) | constant | ×2 | ×2 | States that wait on the supervisor or the user: the Waiting block at the top of Working. | `src/frontend/features/factory/states.ts:36` |
| [`knownState`](#interface-knownState) | function | ×2 | ×3 | `state` itself when this frontend knows it, else `unknown`. | `src/frontend/features/factory/states.ts:23-25` |
| [`taskRevision`](#interface-taskRevision) | function | ×2 | ×3 | What moves when the task's session grows: its state, its runner and its usage. | `src/frontend/features/factory/states.ts:75-78` |
| [`BOARD_COLUMNS`](#interface-BOARD_COLUMNS) | constant | ×1 | ×1 | Board columns in display order, every shown state belongs to exactly one. Working holds the waiting states too, in its… | `src/frontend/features/factory/states.ts:39-43` |
| [`waveRevision`](#interface-waveRevision) | function | ×1 | ×2 | What moves when a wave's work does: its stage, its runner, what it waits for, its tasks' states, its last review or… | `src/frontend/features/factory/states.ts:81-84` |

<a id="interface-shownState"></a>

**`shownState`** · `src/frontend/features/factory/states.ts:17-20` · function · ×6 files · ×11 uses

```ts
export function shownState(task: Pick<FactoryTask, "state" | "interrupted">): FactoryShownState
```

The state the screens show for `task`.

- `starting`: its session has no factory state yet, shown as "Launching session" until the agent works
- `interrupted`: the core reports the task interrupted (no runner lives), also before its first factory state

<a id="interface-FINISHED_STATES"></a>

**`FINISHED_STATES`** · `src/frontend/features/factory/states.ts:46` · constant · ×4 files · ×5 uses

```ts
export const FINISHED_STATES: readonly FactoryShownState[]
```

States of a finished task: its diff no longer moves.

<a id="interface-taskStatusLine"></a>

**`taskStatusLine`** · `src/frontend/features/factory/states.ts:49-55` · function · ×4 files · ×4 uses

```ts
export function taskStatusLine(task: Pick<FactoryTask, "state" | "interrupted" | "round"> & Partial<Pick<FactoryTask, "reason">>): string
```

One-line status of a task: the shown state, the round once the first one started, and until when it waits for a rate limit.

<a id="interface-statusTone"></a>

**`statusTone`** · `src/frontend/features/factory/states.ts:58-65` · function · ×3 files · ×3 uses

```ts
export function statusTone(state: FactoryShownState): StatusTone
```

Visual weight of a state: what is running, what is reviewed or merged, what waits on the user, what failed.

<a id="interface-taskTone"></a>

**`taskTone`** · `src/frontend/features/factory/states.ts:68-72` · function · ×3 files · ×3 uses

```ts
export function taskTone(task: Pick<FactoryTask, "state" | "interrupted" | "running">): StatusTone
```

Tone of a task's dot: its state's, pulsing only while a runner holds the task.

<a id="interface-WAITING_STATES"></a>

**`WAITING_STATES`** · `src/frontend/features/factory/states.ts:36` · constant · ×2 files · ×2 uses

```ts
export const WAITING_STATES: readonly FactoryShownState[]
```

States that wait on the supervisor or the user: the Waiting block at the top of Working.

<a id="interface-knownState"></a>

**`knownState`** · `src/frontend/features/factory/states.ts:23-25` · function · ×2 files · ×3 uses

```ts
export function knownState(state: FactoryTaskState): FactoryShownState
```

`state` itself when this frontend knows it, else `unknown`.

<a id="interface-taskRevision"></a>

**`taskRevision`** · `src/frontend/features/factory/states.ts:75-78` · function · ×2 files · ×3 uses

```ts
export function taskRevision(task: FactoryTask | undefined): string
```

What moves when the task's session grows: its state, its runner and its usage.

<a id="interface-BOARD_COLUMNS"></a>

**`BOARD_COLUMNS`** · `src/frontend/features/factory/states.ts:39-43` · constant · ×1 files · ×1 uses

```ts
export const BOARD_COLUMNS: readonly BoardColumn[]
```

Board columns in display order, every shown state belongs to exactly one. Working holds the waiting states too, in its Waiting block.

<a id="interface-waveRevision"></a>

**`waveRevision`** · `src/frontend/features/factory/states.ts:81-84` · function · ×1 files · ×2 uses

```ts
export function waveRevision(wave: FactoryBoardWave): string
```

What moves when a wave's work does: its stage, its runner, what it waits for, its tasks' states, its last review or merge and its usage.
