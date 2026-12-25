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
- A revision text that changes when a task's state, round, time, runner or output changes; the task screens and the agent window read a task's details again on it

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
| [`shownState`](#interface-shownState) | function | ×6 | ×11 | The state the screens show for `task`. | `src/frontend/features/factory/states.ts:18-21` |
| [`FINISHED_STATES`](#interface-FINISHED_STATES) | constant | ×4 | ×5 | States of a finished task: its diff no longer moves. | `src/frontend/features/factory/states.ts:60` |
| [`taskStatusLine`](#interface-taskStatusLine) | function | ×4 | ×4 | One-line status of a task: the shown state, and the round once the first one started. | `src/frontend/features/factory/states.ts:63-67` |
| [`STATE_LABELS`](#interface-STATE_LABELS) | constant | ×3 | ×3 |  | `src/frontend/features/factory/states.ts:28-39` |
| [`statusTone`](#interface-statusTone) | function | ×3 | ×3 | Visual weight of a state: what is running, what is reviewed or merged, what waits on the user, what failed. | `src/frontend/features/factory/states.ts:70-77` |
| [`taskRevision`](#interface-taskRevision) | function | ×3 | ×7 | What moves when the task's session grows: its state, its runner and its usage. | `src/frontend/features/factory/states.ts:87-90` |
| [`taskTone`](#interface-taskTone) | function | ×3 | ×3 | Tone of a task's dot: its state's, pulsing only while a runner holds the task. | `src/frontend/features/factory/states.ts:80-84` |
| [`WAITING_STATES`](#interface-WAITING_STATES) | constant | ×2 | ×2 | States that wait on the supervisor or the user: the Waiting block at the top of Working. | `src/frontend/features/factory/states.ts:50` |
| [`knownState`](#interface-knownState) | function | ×2 | ×3 | `state` itself when this frontend knows it, else `unknown`. | `src/frontend/features/factory/states.ts:24-26` |
| [`BOARD_COLUMNS`](#interface-BOARD_COLUMNS) | constant | ×1 | ×1 | Board columns in display order, every shown state belongs to exactly one. Working holds the waiting states too, in its… | `src/frontend/features/factory/states.ts:53-57` |
| [`FactoryShownState`](#interface-FactoryShownState) | type | ×0 | ×0 | A task's state as shown: one of the factory's, or `starting` (none yet), `interrupted` or `unknown`. | `src/frontend/features/factory/states.ts:10` |

<a id="interface-shownState"></a>

**`shownState`** · `src/frontend/features/factory/states.ts:18-21` · function · ×6 files · ×11 uses

```ts
export function shownState(task: Pick<FactoryTask, "state" | "interrupted">): FactoryShownState
```

The state the screens show for `task`.

- `starting`: its session has no factory state yet, shown as "Launching session" until the agent works
- `interrupted`: the core reports the task interrupted (no runner lives), also before its first factory state

<a id="interface-FINISHED_STATES"></a>

**`FINISHED_STATES`** · `src/frontend/features/factory/states.ts:60` · constant · ×4 files · ×5 uses

```ts
export const FINISHED_STATES: readonly FactoryShownState[]
```

States of a finished task: its diff no longer moves.

<a id="interface-taskStatusLine"></a>

**`taskStatusLine`** · `src/frontend/features/factory/states.ts:63-67` · function · ×4 files · ×4 uses

```ts
export function taskStatusLine(task: Pick<FactoryTask, "state" | "interrupted" | "round">): string
```

One-line status of a task: the shown state, and the round once the first one started.

<a id="interface-STATE_LABELS"></a>

**`STATE_LABELS`** · `src/frontend/features/factory/states.ts:28-39` · constant · ×3 files · ×3 uses

```ts
export const STATE_LABELS: Record<FactoryShownState, string>
```

<a id="interface-statusTone"></a>

**`statusTone`** · `src/frontend/features/factory/states.ts:70-77` · function · ×3 files · ×3 uses

```ts
export function statusTone(state: FactoryShownState): StatusTone
```

Visual weight of a state: what is running, what is reviewed or merged, what waits on the user, what failed.

<a id="interface-taskRevision"></a>

**`taskRevision`** · `src/frontend/features/factory/states.ts:87-90` · function · ×3 files · ×7 uses

```ts
export function taskRevision(task: FactoryTask | undefined): string
```

What moves when the task's session grows: its state, its runner and its usage.

<a id="interface-taskTone"></a>

**`taskTone`** · `src/frontend/features/factory/states.ts:80-84` · function · ×3 files · ×3 uses

```ts
export function taskTone(task: Pick<FactoryTask, "state" | "interrupted" | "running">): StatusTone
```

Tone of a task's dot: its state's, pulsing only while a runner holds the task.

<a id="interface-WAITING_STATES"></a>

**`WAITING_STATES`** · `src/frontend/features/factory/states.ts:50` · constant · ×2 files · ×2 uses

```ts
export const WAITING_STATES: readonly FactoryShownState[]
```

States that wait on the supervisor or the user: the Waiting block at the top of Working.

<a id="interface-knownState"></a>

**`knownState`** · `src/frontend/features/factory/states.ts:24-26` · function · ×2 files · ×3 uses

```ts
export function knownState(state: FactoryTaskState): FactoryShownState
```

`state` itself when this frontend knows it, else `unknown`.

<a id="interface-BOARD_COLUMNS"></a>

**`BOARD_COLUMNS`** · `src/frontend/features/factory/states.ts:53-57` · constant · ×1 files · ×1 uses

```ts
export const BOARD_COLUMNS: readonly BoardColumn[]
```

Board columns in display order, every shown state belongs to exactly one. Working holds the waiting states too, in its Waiting block.

<a id="interface-FactoryShownState"></a>

**`FactoryShownState`** · `src/frontend/features/factory/states.ts:10` · type · ×0 files · ×0 uses

```ts
export type FactoryShownState
```

A task's state as shown: one of the factory's, or `starting` (none yet), `interrupted` or `unknown`.
