# `packages/agent-factory/src/wave/wave-update.ts`

Changes a declared wave or its tasks and answers what a task's run takes from its wave.

The supervisor and the orchestrator use it to correct a plan in flight instead of cancelling and declaring anew. Changes are stored as events in the wave's log; the coder of a running task is sent the changed parts. A task's run, on Pi or as a thread, also asks here whether its wave still allows its merge, and sets its title here.

Consumes:
- The wave's log and its lock, under which a wave's or pending task's change is checked against the state and appended; a started task's body is appended there without another state check
- The contracts lock, under which a task record's title is changed
- A check of specification ids handed in by the caller, because the plan area lies above this one

Provides:
- A pending task's title, body, order, files list, `reads`, model and review setting can change, not its role; a started one only its body, and only while its wave is orchestrating or building and the task is not done, cancelled or merging
- A change of a pending task answers `newPaths`: the given paths in `files` and `reads` that the wave's central branch lacks, never refused for that
- A changed goal sends a started wave back to its orchestrator before it is reviewed
- A message a coder's host refused because the task is done is told to the supervisor as a note, unless the wave was removed
- The keys of `factory.yaml` a process of the wave ignores are told to the supervisor as a note, unless the wave's log already holds a note with that text
- A new text for a pending task replaces the whole text
- For a task's run: its wave, the reason its merge must not land, the test files the wave's task names now, its key and plan, the ids of the points a minors task was given (empty for other tasks), and the ids of the rejecting findings of the wave's last judged final review (empty unless it rejected), which a coder may answer
- The retitling of a task

Invariants:
- Once a wave's review began, its tasks are refused their merge until the wave builds or is orchestrated again: the reviewed tree is what lands
- Every refusal of a started task's change comes before the message to its coder: a coder that was told must find the change stored
- The spec for a launch is read and the launch recorded in one append under the log's lock, so no update slips in between
- The order of waves can change only while none of the wave's tasks has started
- A changed task order or files list is refused when any two open tasks of the wave that share a file would have no order
- A title changed by `tasks.update`, or by `waves.update` on a wave without a goal, must pass the whole commit title check (conventional form, length, no control characters, no factory ID); a wave with a goal needs the conventional form alone
- A non-empty list of specifications is checked and appended under the plan-records lock, taken before the wave's log lock; any other update takes only the log lock

Facts:
- A task counts as started when it has a record even without its start event, since a runner may have died in between; a recorded launch counts only while a runner lives
- The scheduler gets no spec when the tasks it waits for changed since it was judged startable; the next look judges it again
- A task with a plain request and one with a structured body take different body fields; a field of the other kind is refused
- A change of the files list or `reads` alone answers no request text, although the task's markdown lists its files
- An empty `reads` list takes a pending task's reads away
- A wave declared with tasks has no orchestrator and cannot get a goal later
- The look for an earlier note of ignored keys is not under the log lock, so two processes at the same moment may both tell it

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/reads.ts`](../agents/reads.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/models.ts`](../base/models.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`noteIgnoredKeys`](#interface-noteIgnoredKeys) | function | ×2 | ×2 | Tells the supervisor `text`, the keys of `factory.yaml` a process of the wave ignores, unless its log holds that note;… | `packages/agent-factory/src/wave/wave-update.ts:328-332` |
| [`noteUndelivered`](#interface-noteUndelivered) | function | ×2 | ×2 | A message accepted for the wave's task `taskId` that reached its coder's host once it was done: told to the supervisor,… | `packages/agent-factory/src/wave/wave-update.ts:338-343` |
| [`retitleTask`](#interface-retitleTask) | function | ×2 | ×2 | Sets the title of the task `taskId`: its record and, for a wave's task, the wave's `update` event. | `packages/agent-factory/src/wave/wave-update.ts:70-82` |
| [`taskRunWave`](#interface-taskRunWave) | function | ×2 | ×3 | The wave of the task `record` (null: none) and why the task's merge must not land now (`mergeRefusal`, null when it… | `packages/agent-factory/src/wave/wave-update.ts:46-67` |
| [`updateWave`](#interface-updateWave) | function | ×2 | ×2 | `waves.update`: the change checked and appended under the log lock as one `update` event. | `packages/agent-factory/src/wave/wave-update.ts:268-311` |
| [`launchSpec`](#interface-launchSpec) | function | ×1 | ×1 | The runner is about to launch the pending task `key`: records a `launch` event and resolves with its spec as folded… | `packages/agent-factory/src/wave/wave-update.ts:89-100` |
| [`takesGoal`](#interface-takesGoal) | constant | ×1 | ×2 | Whether a wave in `stage` takes a new goal. | `packages/agent-factory/src/wave/wave-update.ts:255` |
| [`updateTask`](#interface-updateTask) | function | ×1 | ×1 | `tasks.update`: a pending task's change appended as one `update` event, a started task's body sent to its coder and… | `packages/agent-factory/src/wave/wave-update.ts:130-189` |
| [`TaskUpdate`](#interface-TaskUpdate) | type | ×0 | ×0 | A task's change: the task by `id` or by `wave` and `key`, the fields that replace its own whole. | `packages/agent-factory/src/wave/wave-update.ts:114` |
| [`TaskUpdated`](#interface-TaskUpdated) | interface | ×0 | ×0 | What `tasks.update` answers: `told` when a coder was sent the change, `request` the task's markdown after a body change. | `packages/agent-factory/src/wave/wave-update.ts:117-124` |
| [`WaveUpdate`](#interface-WaveUpdate) | interface | ×0 | ×0 | A wave's change: `after` names waves by tag or id, `specifications` replaces the ids it serves. | `packages/agent-factory/src/wave/wave-update.ts:258-265` |

<a id="interface-noteIgnoredKeys"></a>

**`noteIgnoredKeys`** · `packages/agent-factory/src/wave/wave-update.ts:328-332` · function · ×2 files · ×2 uses

```ts
export async function noteIgnoredKeys(waveId: string, text: string): Promise<void>
```

Tells the supervisor `text`, the keys of `factory.yaml` a process of the wave ignores, unless its log holds that note; two processes at the same moment may both tell it.

<a id="interface-noteUndelivered"></a>

**`noteUndelivered`** · `packages/agent-factory/src/wave/wave-update.ts:338-343` · function · ×2 files · ×2 uses

```ts
export async function noteUndelivered(waveId: string, taskId: string, message: string): Promise<void>
```

A message accepted for the wave's task `taskId` that reached its coder's host once it was done: told to the supervisor,
so it is not lost. A removed wave has nobody left to tell.

<a id="interface-retitleTask"></a>

**`retitleTask`** · `packages/agent-factory/src/wave/wave-update.ts:70-82` · function · ×2 files · ×2 uses

```ts
export async function retitleTask(taskId: string, title: string): Promise<void>
```

Sets the title of the task `taskId`: its record and, for a wave's task, the wave's `update` event.

<a id="interface-taskRunWave"></a>

**`taskRunWave`** · `packages/agent-factory/src/wave/wave-update.ts:46-67` · function · ×2 files · ×3 uses

```ts
export async function taskRunWave(record: TaskRecord): Promise<{ id: string; mergeRefusal: string | null; testFiles: string[]; key: string | null; plan: string | null; pointIds: string[]; rejectedFindingIds: string[] } | null>
```

The wave of the task `record` (null: none) and why the task's merge must not land now
(`mergeRefusal`, null when it may; invariant 2): a task of a wave whose review began (`reviewBegan`) would bring commits
onto the wave's central branch that its gates and reviewer never saw, or that are lost once it merged. The plugin asks right before a task merges, so
no path (an action, a `/factory` command typed into the session, a resume) gets past it. A task outside a wave
merges as before. `testFiles`: the test files the wave's task names now, read at every call so a `tasks.update`
holds for the next round. `key` (null when the wave lists no such task) and `plan` name the task's gate runs and merge
in the run facts. `pointIds`: the ids of the points a minors task was given, empty for any other task.
`rejectedFindingIds`: the ids of the rejecting findings of the wave's last judged final review, empty unless it rejected.

<a id="interface-updateWave"></a>

**`updateWave`** · `packages/agent-factory/src/wave/wave-update.ts:268-311` · function · ×2 files · ×2 uses

```ts
export async function updateWave(update: WaveUpdate, env: RunnerEnv | undefined, planSteps: Pick<WavePlanSteps, "withGoalsKept">): Promise<{ wave: WaveView; changed: boolean }>
```

`waves.update`: the change checked and appended under the log lock as one `update` event.

<a id="interface-launchSpec"></a>

**`launchSpec`** · `packages/agent-factory/src/wave/wave-update.ts:89-100` · function · ×1 files · ×1 uses

```ts
export async function launchSpec(id: string, key: string, after: readonly string[]): Promise<FoldedTask | null>
```

The runner is about to launch the pending task `key`: records a `launch` event and resolves with its spec as folded
under the log lock (the latest update in), null when it is no longer pending, the wave no longer builds or its `after`
is no longer the one (`after`) the scheduler found done.

<a id="interface-takesGoal"></a>

**`takesGoal`** · `packages/agent-factory/src/wave/wave-update.ts:255` · constant · ×1 files · ×2 uses

```ts
export const takesGoal
```

Whether a wave in `stage` takes a new goal.

<a id="interface-updateTask"></a>

**`updateTask`** · `packages/agent-factory/src/wave/wave-update.ts:130-189` · function · ×1 files · ×1 uses

```ts
export async function updateTask(update: TaskUpdate, env?: RunnerEnv): Promise<TaskUpdated>
```

`tasks.update`: a pending task's change appended as one `update` event, a started task's body sent to its coder and stored.
A given text replaces the whole text.

<a id="interface-TaskUpdate"></a>

**`TaskUpdate`** · `packages/agent-factory/src/wave/wave-update.ts:114` · type · ×0 files · ×0 uses

```ts
export type TaskUpdate
```

A task's change: the task by `id` or by `wave` and `key`, the fields that replace its own whole.

<a id="interface-TaskUpdated"></a>

**`TaskUpdated`** · `packages/agent-factory/src/wave/wave-update.ts:117-124` · interface · ×0 files · ×0 uses

```ts
export interface TaskUpdated
```

What `tasks.update` answers: `told` when a coder was sent the change, `request` the task's markdown after a body change.

<a id="interface-WaveUpdate"></a>

**`WaveUpdate`** · `packages/agent-factory/src/wave/wave-update.ts:258-265` · interface · ×0 files · ×0 uses

```ts
export interface WaveUpdate
```

A wave's change: `after` names waves by tag or id, `specifications` replaces the ids it serves.
