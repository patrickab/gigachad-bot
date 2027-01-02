# `src/frontend/features/factory/states.ts`

Gives the factory screens a task's status line, dot colour and board column, and tells when its details moved

The factory screens of desktop and phone take these from one place, so board, task screen and timeline agree. Which state a task shows is decided in `panel/taskLook.ts`, shared with the factory panel, and passed on from here.

Consumes:
- The factory's task record: state, round, reason, usage, whether it was interrupted and whether a runner holds it
- The shown state of a task (`panel/taskLook.ts`), with `interrupted`, `starting` and `unknown` beyond the factory's own states
- The shared words for each shown state
- The factory's published prefix of a rate-limit reason

Provides:
- The board columns and which states wait on the user or supervisor
- A one-line status of state and round, plus the reason while a running task waits for a rate limit
- The colour tone of a state and of a task's dot
- A revision text of a task's or wave's row: details are read again when it changes
- One import place for the task's shown state, the finished states and a wave's tone and end, which live in `panel/`

Invariants:
- Every shown state belongs to exactly one board column

Facts:
- The rate-limit wait is recognised by the prefix of the free-text `reason`; no typed field says it
- A task's dot pulses only while a runner holds the task

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/factory/panel/taskLook.ts`](panel/taskLook.ts.md)
- [`src/frontend/features/factory/panel/waveTone.ts`](panel/waveTone.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPage.tsx`](AgentPage.tsx.md)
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
- [`src/frontend/features/mobile/thread/ThreadFactory.tsx`](../mobile/thread/ThreadFactory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`shownState`](panel/taskLook.ts.md#interface-shownState) | re-export | ×5 | ×10 | from src/frontend/features/factory/panel/taskLook.ts | `src/frontend/features/factory/states.ts:62` |
| [`FINISHED_STATES`](panel/taskLook.ts.md#interface-FINISHED_STATES) | re-export | ×4 | ×5 | from src/frontend/features/factory/panel/taskLook.ts | `src/frontend/features/factory/states.ts:62` |
| [`taskStatusLine`](#interface-taskStatusLine) | function | ×4 | ×4 | The shown state, the round once the first one started, and until when the task waits for a rate limit. | `src/frontend/features/factory/states.ts:27-33` |
| [`taskTone`](#interface-taskTone) | function | ×4 | ×4 | Tone of a task's dot: its state's, pulsing only while a runner holds the task. | `src/frontend/features/factory/states.ts:44-48` |
| [`isWaveFinal`](panel/waveTone.ts.md#interface-isWaveFinal) | re-export | ×3 | ×6 | from src/frontend/features/factory/panel/waveTone.ts | `src/frontend/features/factory/states.ts:63` |
| [`WAITING_STATES`](#interface-WAITING_STATES) | constant | ×2 | ×2 | States that wait on the supervisor or the user. | `src/frontend/features/factory/states.ts:17` |
| [`knownState`](panel/taskLook.ts.md#interface-knownState) | re-export | ×2 | ×3 | from src/frontend/features/factory/panel/taskLook.ts | `src/frontend/features/factory/states.ts:62` |
| [`statusTone`](#interface-statusTone) | function | ×2 | ×2 |  | `src/frontend/features/factory/states.ts:35-41` |
| [`taskRevision`](#interface-taskRevision) | function | ×2 | ×3 | Differs once the task's state, runner or usage moved, so that its details are read again. | `src/frontend/features/factory/states.ts:51-54` |
| [`waveTone`](panel/waveTone.ts.md#interface-waveTone) | re-export | ×2 | ×2 | from src/frontend/features/factory/panel/waveTone.ts | `src/frontend/features/factory/states.ts:63` |
| [`BOARD_COLUMNS`](#interface-BOARD_COLUMNS) | constant | ×1 | ×1 | Board columns in display order; every shown state belongs to exactly one. | `src/frontend/features/factory/states.ts:20-24` |
| [`waveRevision`](#interface-waveRevision) | function | ×1 | ×2 | Differs once the wave's stage, tasks or usage moved, so that its details are read again. | `src/frontend/features/factory/states.ts:57-60` |

<a id="interface-shownState"></a>

**`shownState`** · `src/frontend/features/factory/states.ts:62` · re-export · ×5 files · ×10 uses

Defined in [`src/frontend/features/factory/panel/taskLook.ts`](panel/taskLook.ts.md#interface-shownState)

<a id="interface-FINISHED_STATES"></a>

**`FINISHED_STATES`** · `src/frontend/features/factory/states.ts:62` · re-export · ×4 files · ×5 uses

Defined in [`src/frontend/features/factory/panel/taskLook.ts`](panel/taskLook.ts.md#interface-FINISHED_STATES)

<a id="interface-taskStatusLine"></a>

**`taskStatusLine`** · `src/frontend/features/factory/states.ts:27-33` · function · ×4 files · ×4 uses

```ts
export function taskStatusLine(task: Pick<FactoryTask, "state" | "interrupted" | "round"> & Partial<Pick<FactoryTask, "reason">>): string
```

The shown state, the round once the first one started, and until when the task waits for a rate limit.

<a id="interface-taskTone"></a>

**`taskTone`** · `src/frontend/features/factory/states.ts:44-48` · function · ×4 files · ×4 uses

```ts
export function taskTone(task: Pick<FactoryTask, "state" | "interrupted" | "running">): StatusTone
```

Tone of a task's dot: its state's, pulsing only while a runner holds the task.

<a id="interface-isWaveFinal"></a>

**`isWaveFinal`** · `src/frontend/features/factory/states.ts:63` · re-export · ×3 files · ×6 uses

Defined in [`src/frontend/features/factory/panel/waveTone.ts`](panel/waveTone.ts.md#interface-isWaveFinal)

<a id="interface-WAITING_STATES"></a>

**`WAITING_STATES`** · `src/frontend/features/factory/states.ts:17` · constant · ×2 files · ×2 uses

```ts
export const WAITING_STATES: readonly FactoryShownState[]
```

States that wait on the supervisor or the user.

<a id="interface-knownState"></a>

**`knownState`** · `src/frontend/features/factory/states.ts:62` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/features/factory/panel/taskLook.ts`](panel/taskLook.ts.md#interface-knownState)

<a id="interface-statusTone"></a>

**`statusTone`** · `src/frontend/features/factory/states.ts:35-41` · function · ×2 files · ×2 uses

```ts
export function statusTone(state: FactoryShownState): StatusTone
```

<a id="interface-taskRevision"></a>

**`taskRevision`** · `src/frontend/features/factory/states.ts:51-54` · function · ×2 files · ×3 uses

```ts
export function taskRevision(task: FactoryTask | undefined): string
```

Differs once the task's state, runner or usage moved, so that its details are read again.

<a id="interface-waveTone"></a>

**`waveTone`** · `src/frontend/features/factory/states.ts:63` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/features/factory/panel/waveTone.ts`](panel/waveTone.ts.md#interface-waveTone)

<a id="interface-BOARD_COLUMNS"></a>

**`BOARD_COLUMNS`** · `src/frontend/features/factory/states.ts:20-24` · constant · ×1 files · ×1 uses

```ts
export const BOARD_COLUMNS: readonly BoardColumn[]
```

Board columns in display order; every shown state belongs to exactly one.

<a id="interface-waveRevision"></a>

**`waveRevision`** · `src/frontend/features/factory/states.ts:57-60` · function · ×1 files · ×2 uses

```ts
export function waveRevision(wave: FactoryWaveRow): string
```

Differs once the wave's stage, tasks or usage moved, so that its details are read again.
