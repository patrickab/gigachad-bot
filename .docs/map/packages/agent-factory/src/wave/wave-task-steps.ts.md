# `packages/agent-factory/src/wave/wave-task-steps.ts`

Finds a task by name and carries out the checked actions on it: start, message, retry, cancel and remove.

The supervisor's and orchestrator's calls of these actions end here. A task of a wave (a group of tasks built together) that has not started exists only in the wave's log, so messaging or cancelling it edits that log, while a started task is reached through its session and its runner.

Consumes:
- The refusal rules of task-views.ts: the checked message, retry, cancel and remove of a started task ask them before they act
- The task lock, held by a task's live runner until it exits
- The order rule of wave-tasks.ts for the tasks that waited for a cancelled pending one

Provides:
- One lookup for all callers: a task by id or unique prefix (a pending task by the first match, not checked for others), or by wave plus the task's key or id
- A task outside a wave is refused when its target is the branch of an open wave
- A supervisor's message to a task of an orchestrated wave is also recorded in the wave, so its orchestrator learns of it
- The rule that a done task of a merged wave has landed whatever its branch holds, for removing one task or the whole wave
- A retry for `waves.retry` that treats the task's blocked wave as building

Invariants:
- Cancelling stops the live runner before it takes the task lock
- For retry and remove the state check runs once without the task lock, so a refusal names the state and not the lock, and again under it
- Dropping a pending task hands what it waited for to the tasks waiting for it, in the same append: else they would be stranded, or lose their order with a task sharing a file

Facts:
- There are two functions called messageTask: the one here checks and tells the wave, the one in task/launch.ts delivers without looking at the wave's stage
- A message without a sender is the factory's own delivery: it gets no sender line and the orchestrator is not told
- Pokes after an action are best effort: the action has happened already and a failed poke is ignored
- A lone task's target branch is checked again just before its record is written, so a wave declared on it meanwhile wins

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/models.ts`](../base/models.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](../task/task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/namespaces.ts`](../actions/namespaces.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](wave-wait.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findTask`](#interface-findTask) | function | ×4 | ×9 | The task whose id is `id` or starts with it; a wave's pending task is refused. | `packages/agent-factory/src/wave/wave-task-steps.ts:55-59` |
| [`cancelTask`](#interface-cancelTask) | function | ×3 | ×3 | Cancels a task (`tasks.cancel` after its state check): the runner holds the task lock until it exits, so stop it, then… | `packages/agent-factory/src/wave/wave-task-steps.ts:146-161` |
| [`findTaskOrPending`](#interface-findTaskOrPending) | function | ×3 | ×4 | The task whose id is `id` or starts with it: its record, else the first such pending task of the waves. | `packages/agent-factory/src/wave/wave-task-steps.ts:38-50` |
| [`isPending`](#interface-isPending) | constant | ×3 | ×4 |  | `packages/agent-factory/src/wave/wave-task-steps.ts:52` |
| [`MessageSender`](#interface-MessageSender) | type | ×2 | ×2 | Who sent a task a message: the orchestrator through its `factory` tool, the supervisor through any other call. | `packages/agent-factory/src/wave/wave-task-steps.ts:205` |
| [`messageTask`](#interface-messageTask) | function | ×2 | ×3 | `tasks.message`: the checks, then the text delivered (a resting task: through a new runner that takes the task lock; a… | `packages/agent-factory/src/wave/wave-task-steps.ts:213-218` |
| [`startLoneTask`](#interface-startLoneTask) | function | ×2 | ×2 | A task outside a wave launched on `target`, by default the branch checked out in `cwd` (`tasks.start`), once its models… | `packages/agent-factory/src/wave/wave-task-steps.ts:296-310` |
| [`TaskName`](#interface-TaskName) | interface | ×1 | ×1 | A task as an action names it: by `id`, or by `wave` and its `key` or `id` in that wave (an orchestrator's call). | `packages/agent-factory/src/wave/wave-task-steps.ts:95-99` |
| [`cancelCheckedTask`](#interface-cancelCheckedTask) | function | ×1 | ×1 | `tasks.cancel` of a started task: its refusal, else cancelled. | `packages/agent-factory/src/wave/wave-task-steps.ts:267-270` |
| [`cancelPendingWaveTask`](#interface-cancelPendingWaveTask) | function | ×1 | ×1 | Drops a wave's pending task in one compare-and-append: a `tasks` event with it `dropped`, and an `update` per task… | `packages/agent-factory/src/wave/wave-task-steps.ts:74-92` |
| [`findWaveTask`](#interface-findWaveTask) | function | ×1 | ×1 | The task of `wave` whose key is `name`, else whose id is or starts with it; `not_found` when the wave has none. | `packages/agent-factory/src/wave/wave-task-steps.ts:102-107` |
| [`hasLandedWithWave`](#interface-hasLandedWithWave) | function | ×1 | ×2 | Whether the task's commits are on the target with its wave's, though a squash or rebase left its branch with others. | `packages/agent-factory/src/wave/wave-task-steps.ts:273-275` |
| [`namedTaskId`](#interface-namedTaskId) | function | ×1 | ×6 | The id of the task `name` names, exactly one way; a name its wave lacks is `not_found`. | `packages/agent-factory/src/wave/wave-task-steps.ts:110-116` |
| [`queueMessage`](#interface-queueMessage) | function | ×1 | ×1 | `tasks.message` to a wave's pending task: an `update` event holding the message with its sender line, which… | `packages/agent-factory/src/wave/wave-task-steps.ts:233-248` |
| [`removeTask`](#interface-removeTask) | function | ×1 | ×1 | `tasks.remove`: its branch and record deleted under the task lock; `dropped` what `force` dropped, or null. | `packages/agent-factory/src/wave/wave-task-steps.ts:278-290` |
| [`retryRestingTask`](#interface-retryRestingTask) | function | ×1 | ×1 | `tasks.retry` but the poke of its wave: the checks (blocked, cancelled or interrupted, continuable), `/factory retry`… | `packages/agent-factory/src/wave/wave-task-steps.ts:193-202` |
| [`retryTask`](#interface-retryTask) | function | ×1 | ×1 | `tasks.retry` but its message: the checked retry, then its wave poked. | `packages/agent-factory/src/wave/wave-task-steps.ts:261-264` |
| [`withTaskLock`](#interface-withTaskLock) | function | ×1 | ×1 | Runs `act` holding the task lock; a lock `act` handed to a runner stays with it. `check` runs first without the lock (a… | `packages/agent-factory/src/wave/wave-task-steps.ts:130-140` |
| [`PendingCancel`](#interface-PendingCancel) | interface | ×0 | ×0 | What `tasks.cancel` answers for a wave's pending task. | `packages/agent-factory/src/wave/wave-task-steps.ts:62-67` |
| [`PendingWaveTask`](#interface-PendingWaveTask) | type | ×0 | ×0 | A wave's task that has not started: its id, its key and its wave. | `packages/agent-factory/src/wave/wave-task-steps.ts:35` |
| [`QueuedMessage`](#interface-QueuedMessage) | interface | ×0 | ×0 | What `tasks.message` answers for a wave's pending task: its message is queued until the task starts. | `packages/agent-factory/src/wave/wave-task-steps.ts:223-227` |
| [`pokeWaveOf`](#interface-pokeWaveOf) | function | ×0 | ×0 | After a task of a wave runs again (`tasks.retry`, `tasks.message`): a runner that rested sees it run, so a stuck wave… | `packages/agent-factory/src/wave/wave-task-steps.ts:184-186` |
| [`requireAction`](#interface-requireAction) | function | ×0 | ×0 | Throws the task's refusal of `action`. `isWaveResuming`: its blocked wave is being retried and counts as building. | `packages/agent-factory/src/wave/wave-task-steps.ts:119-124` |
| [`requireNoOpenWaveCentral`](#interface-requireNoOpenWaveCentral) | function | ×0 | ×0 | Refuses a task outside a wave whose target is the central branch of a wave not merged or cancelled (invariant 13): the… | `packages/agent-factory/src/wave/wave-task-steps.ts:167-177` |

<a id="interface-findTask"></a>

**`findTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:55-59` · function · ×4 files · ×9 uses

```ts
export async function findTask(id: string): Promise<TaskRecord>
```

The task whose id is `id` or starts with it; a wave's pending task is refused.

<a id="interface-cancelTask"></a>

**`cancelTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:146-161` · function · ×3 files · ×3 uses

```ts
export async function cancelTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<void>
```

Cancels a task (`tasks.cancel` after its state check): the runner holds the task lock until it exits, so stop it,
then take the lock and send `/factory cancel`.

<a id="interface-findTaskOrPending"></a>

**`findTaskOrPending`** · `packages/agent-factory/src/wave/wave-task-steps.ts:38-50` · function · ×3 files · ×4 uses

```ts
export async function findTaskOrPending(id: string): Promise<TaskRecord | PendingWaveTask>
```

The task whose id is `id` or starts with it: its record, else the first such pending task of the waves.

<a id="interface-isPending"></a>

**`isPending`** · `packages/agent-factory/src/wave/wave-task-steps.ts:52` · constant · ×3 files · ×4 uses

```ts
export const isPending
```

<a id="interface-MessageSender"></a>

**`MessageSender`** · `packages/agent-factory/src/wave/wave-task-steps.ts:205` · type · ×2 files · ×2 uses

```ts
export type MessageSender
```

Who sent a task a message: the orchestrator through its `factory` tool, the supervisor through any other call.

<a id="interface-messageTask"></a>

**`messageTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:213-218` · function · ×2 files · ×3 uses

```ts
export async function messageTask(record: TaskRecord, text: string, env: RunnerEnv | undefined, sender?: MessageSender): Promise<void>
```

`tasks.message`: the checks, then the text delivered (a resting task: through a new runner that takes the task lock;
a live runner: handed to it and seen delivered), then its wave poked. `sender` absent: the factory's own delivery.

<a id="interface-startLoneTask"></a>

**`startLoneTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:296-310` · function · ×2 files · ×2 uses

```ts
export async function startLoneTask({
  cwd,
  target: givenTarget,
  ...input
}: Omit<LaunchInput, "target" | "beforeRecord"> & { overrides: StoredSettings; cwd: string | undefined; target?: string }): Promise<TaskView>
```

A task outside a wave launched on `target`, by default the branch checked out in `cwd` (`tasks.start`), once its
models are available; answers its view.

<a id="interface-TaskName"></a>

**`TaskName`** · `packages/agent-factory/src/wave/wave-task-steps.ts:95-99` · interface · ×1 files · ×1 uses

```ts
export interface TaskName
```

A task as an action names it: by `id`, or by `wave` and its `key` or `id` in that wave (an orchestrator's call).

<a id="interface-cancelCheckedTask"></a>

**`cancelCheckedTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:267-270` · function · ×1 files · ×1 uses

```ts
export async function cancelCheckedTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<void>
```

`tasks.cancel` of a started task: its refusal, else cancelled.

<a id="interface-cancelPendingWaveTask"></a>

**`cancelPendingWaveTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:74-92` · function · ×1 files · ×1 uses

```ts
export async function cancelPendingWaveTask({ key, wave }: PendingWaveTask, env: RunnerEnv | undefined): Promise<PendingCancel>
```

Drops a wave's pending task in one compare-and-append: a `tasks` event with it `dropped`, and an `update` per task
whose `after` names it, with what it waited for in its place (`afterWithout`): none is stranded, and tasks sharing a
file keep their order. Then pokes the wave.

<a id="interface-findWaveTask"></a>

**`findWaveTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:102-107` · function · ×1 files · ×1 uses

```ts
export async function findWaveTask(wave: string, name: string): Promise<{ waveId: string; task: FoldedTask }>
```

The task of `wave` whose key is `name`, else whose id is or starts with it; `not_found` when the wave has none.

<a id="interface-hasLandedWithWave"></a>

**`hasLandedWithWave`** · `packages/agent-factory/src/wave/wave-task-steps.ts:273-275` · function · ×1 files · ×2 uses

```ts
export function hasLandedWithWave(view: TaskView, waveStage: WaveStage | undefined): boolean
```

Whether the task's commits are on the target with its wave's, though a squash or rebase left its branch with others.

<a id="interface-namedTaskId"></a>

**`namedTaskId`** · `packages/agent-factory/src/wave/wave-task-steps.ts:110-116` · function · ×1 files · ×6 uses

```ts
export async function namedTaskId({ id, wave, key }: TaskName, action: string): Promise<string>
```

The id of the task `name` names, exactly one way; a name its wave lacks is `not_found`.

<a id="interface-queueMessage"></a>

**`queueMessage`** · `packages/agent-factory/src/wave/wave-task-steps.ts:233-248` · function · ×1 files · ×1 uses

```ts
export async function queueMessage({ key, wave }: PendingWaveTask, text: string, env: RunnerEnv | undefined, sender: MessageSender): Promise<QueuedMessage>
```

`tasks.message` to a wave's pending task: an `update` event holding the message with its sender line, which
`startWaveTasks` delivers once the task started; a supervisor's is also a wave `message` its orchestrator is told.

<a id="interface-removeTask"></a>

**`removeTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:278-290` · function · ×1 files · ×1 uses

```ts
export async function removeTask(record: TaskRecord, force: boolean): Promise<{ removed: string; dropped: string | null }>
```

`tasks.remove`: its branch and record deleted under the task lock; `dropped` what `force` dropped, or null.

<a id="interface-retryRestingTask"></a>

**`retryRestingTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:193-202` · function · ×1 files · ×1 uses

```ts
export async function retryRestingTask(record: TaskRecord, env?: RunnerEnv, isWaveResuming = false): Promise<void>
```

`tasks.retry` but the poke of its wave: the checks (blocked, cancelled or interrupted, continuable),
`/factory retry` to its session and the wait until its runner started. Throws the refusal, or that the runner did not
start, as a `FactoryError`. `waves.retry` retries its interrupted tasks through it and pokes the wave once.

<a id="interface-retryTask"></a>

**`retryTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:261-264` · function · ×1 files · ×1 uses

```ts
export async function retryTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<void>
```

`tasks.retry` but its message: the checked retry, then its wave poked.

<a id="interface-withTaskLock"></a>

**`withTaskLock`** · `packages/agent-factory/src/wave/wave-task-steps.ts:130-140` · function · ×1 files · ×1 uses

```ts
export async function withTaskLock<T>(record: TaskRecord, check: (view: TaskView) => Promise<void>, act: (view: TaskView) => Promise<T>): Promise<T>
```

Runs `act` holding the task lock; a lock `act` handed to a runner stays with it. `check` runs first without the lock
(a refusal names the state, not the lock) and again under it.

<a id="interface-PendingCancel"></a>

**`PendingCancel`** · `packages/agent-factory/src/wave/wave-task-steps.ts:62-67` · interface · ×0 files · ×0 uses

```ts
export interface PendingCancel
```

What `tasks.cancel` answers for a wave's pending task.

<a id="interface-PendingWaveTask"></a>

**`PendingWaveTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:35` · type · ×0 files · ×0 uses

```ts
export type PendingWaveTask
```

A wave's task that has not started: its id, its key and its wave.

<a id="interface-QueuedMessage"></a>

**`QueuedMessage`** · `packages/agent-factory/src/wave/wave-task-steps.ts:223-227` · interface · ×0 files · ×0 uses

```ts
export interface QueuedMessage
```

What `tasks.message` answers for a wave's pending task: its message is queued until the task starts.

<a id="interface-pokeWaveOf"></a>

**`pokeWaveOf`** · `packages/agent-factory/src/wave/wave-task-steps.ts:184-186` · function · ×0 files · ×0 uses

```ts
export async function pokeWaveOf(record: TaskRecord, env?: RunnerEnv): Promise<void>
```

After a task of a wave runs again (`tasks.retry`, `tasks.message`): a runner that rested sees it run,
so a stuck wave is not taken for interrupted meanwhile. Best effort: the task's action has happened already, and a
failed poke leaves only what `waves.retry` sets right.

<a id="interface-requireAction"></a>

**`requireAction`** · `packages/agent-factory/src/wave/wave-task-steps.ts:119-124` · function · ×0 files · ×0 uses

```ts
export async function requireAction(record: TaskRecord, view: TaskView, action: TaskActionName, isWaveResuming = false): Promise<void>
```

Throws the task's refusal of `action`. `isWaveResuming`: its blocked wave is being retried and counts as building.

<a id="interface-requireNoOpenWaveCentral"></a>

**`requireNoOpenWaveCentral`** · `packages/agent-factory/src/wave/wave-task-steps.ts:167-177` · function · ×0 files · ×0 uses

```ts
export async function requireNoOpenWaveCentral(repo: string, target: string): Promise<void>
```

Refuses a task outside a wave whose target is the central branch of a wave not merged or cancelled (invariant 13): the wave
would neither wait for it nor watch it, and its gates and reviewer would see a change none of its tasks made.
