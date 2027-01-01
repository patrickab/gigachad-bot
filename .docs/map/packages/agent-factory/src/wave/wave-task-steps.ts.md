# `packages/agent-factory/src/wave/wave-task-steps.ts`

Finds a task by name and carries out the checked actions on it: start, message, retry, cancel and remove.

The supervisor's and orchestrator's calls of these actions end here. A task of a wave (a group of tasks built together) that has not started exists only in the wave's log: cancelling it edits that log. A started task's cancel is remembered on disk and recorded here without a runner, so it survives the death of whoever asked.

Consumes:
- The refusal rules of task-views.ts: the checked message, retry, cancel and remove of a started task ask them before they act
- The task lock, held by a task's live runner until it exits
- The order rule of wave-tasks.ts for the tasks that waited for a cancelled pending one
- The cancel request mark of task/tasks.ts, and the cancel without a runner of task/thread-task.ts
- The cancel of an owner's scouts (agents/scouts.ts), for the scouts of a cancelled task

Provides:
- The lookup for callers that act: a task by id or unique prefix (a pending task by the first match, not checked for others), or by wave plus the task's key or id
- The lookup for reading actions: by id, the start of it or the task's key alone, with keys and pending tasks taken from the recent and open waves; a text that fits several tasks is refused as `invalid` with each of them
- The start of a task outside a wave, after its coder model is checked; refused when its target is the branch of an open wave
- What somebody says to a coder goes into its message pool, for a pending task too, which gets it at its start
- The rule that a done task of a merged wave has landed whatever its branch holds
- A retry for `waves.retry` that treats the task's blocked wave as building
- A cancel that returns once the final state is recorded, `cancelled` or `done` for a task that got there first, and answers the task's scouts it could not cancel
- Completion of cancels asked for and not yet recorded, for the task's runner and the wave's runner
- The one rule for waking a wave after an action on it: the action has happened, so a failed wake is logged and not thrown

Invariants:
- Cancelling stores its request before anything else, then stops the live runner, takes the task lock and records; the request ends only after the state is recorded and the task's scouts were asked to cancel
- A retry of the task ends an earlier cancel's request
- For retry and remove the state check runs once without the task lock, so a refusal names the state and not the lock, and again under it
- Dropping a pending task hands what it waited for to the tasks waiting for it, in the same append: else they would be stranded, or lose their order with a task sharing a file

Facts:
- The reading lookup reads the waves unless the text is the full id of a started task; a wave that cannot be read fails (`failed`, naming it) only a name that fits no task elsewhere, so a name that fits one readable task is answered even if the unreadable wave holds another
- The acting lookup by id or prefix throws on an unreadable wave once it has to search the waves for a pending task
- `task/thread-task.ts` is imported only when a cancel is recorded: it is large, and every read of the tasks reaches this file, so keep it out of the static imports
- A cancel tries for a held task lock for 10 s, not at all while a user's Pi holds it, then fails `busy` with the request kept
- The task's scouts are cancelled by whoever records the cancel, under the task lock: a cancel that fails `busy` leaves them until the request is completed
- A scout that could not be cancelled does not undo the task's cancel
- Completing several requests asks again for each, also under the lock: a retry may have ended one meanwhile, and its runner must not be stopped
- A cancel or removal of a started task wakes only a wave that is neither merged, cancelled nor removed: its runner may rest because of the task
- A wave record that cannot be read when such a wake is judged is logged as a failed wake
- There are two functions called messageTask: the one here checks and speaks through the pool, the one in task/launch.ts hands a text to the runner past the pool
- A message without a speaker is the factory's own: it goes past the pool and the orchestrator is not told
- A lone task's target branch is checked again just before its record is written, so a wave declared on it meanwhile wins
- Dropping a pending task or removing a task sends back what still waits for its coder; a failure there does not stop the action

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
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
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](coder-seat.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](wave-wait.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cancelTask`](#interface-cancelTask) | function | ×3 | ×3 | Cancels a task (`tasks.cancel` after its state check) and pokes its wave; resolves once the final state is recorded:… | `packages/agent-factory/src/wave/wave-task-steps.ts:209-229` |
| [`findTask`](#interface-findTask) | function | ×3 | ×4 | The task whose id is `id` or starts with it; a wave's pending task is refused. | `packages/agent-factory/src/wave/wave-task-steps.ts:113-115` |
| [`findTaskOrPending`](#interface-findTaskOrPending) | function | ×3 | ×5 | The task whose id is `id` or starts with it: its record, else the first such pending task of the waves. | `packages/agent-factory/src/wave/wave-task-steps.ts:53-65` |
| [`isPending`](#interface-isPending) | constant | ×3 | ×6 |  | `packages/agent-factory/src/wave/wave-task-steps.ts:67` |
| [`namedTaskId`](#interface-namedTaskId) | function | ×2 | ×9 | The id of the task `name` names, exactly one way; a name its wave lacks is `not_found`. | `packages/agent-factory/src/wave/wave-task-steps.ts:172-178` |
| [`startLoneTask`](#interface-startLoneTask) | function | ×2 | ×2 | A task outside a wave launched on `target`, by default the branch checked out in `cwd` (`tasks.start`), once its models… | `packages/agent-factory/src/wave/wave-task-steps.ts:431-445` |
| [`wakeWave`](#interface-wakeWave) | function | ×2 | ×4 | Has the wave `id` looked at after an action on it, by default through a poke of its runner (`wake`). The action has… | `packages/agent-factory/src/wave/wave-task-steps.ts:301-307` |
| [`MessageSender`](#interface-MessageSender) | type | ×1 | ×1 | Who calls `tasks.message`: the orchestrator through its `factory` tool, the owner or a supervisor through any other… | `packages/agent-factory/src/wave/wave-task-steps.ts:349` |
| [`TaskName`](#interface-TaskName) | interface | ×1 | ×1 | A task as an action names it: by `id`, or by `wave` and its `key` or `id` in that wave (an orchestrator's call). | `packages/agent-factory/src/wave/wave-task-steps.ts:157-161` |
| [`cancelCheckedTask`](#interface-cancelCheckedTask) | function | ×1 | ×1 | `tasks.cancel` of a started task: its refusal, else cancelled. | `packages/agent-factory/src/wave/wave-task-steps.ts:394-397` |
| [`cancelPendingWaveTask`](#interface-cancelPendingWaveTask) | function | ×1 | ×1 | Drops a wave's pending task in one compare-and-append: a `tasks` event with it `dropped`, and an `update` per task… | `packages/agent-factory/src/wave/wave-task-steps.ts:136-154` |
| [`completeRequestedCancel`](#interface-completeRequestedCancel) | function | ×1 | ×1 | Completes the cancel asked for the task `id`, if one is; the caller holds the task lock and no other runner lives. | `packages/agent-factory/src/wave/wave-task-steps.ts:262-264` |
| [`completeRequestedCancels`](#interface-completeRequestedCancels) | function | ×1 | ×1 | Completes the cancels asked for the tasks `ids`; a failed one is told to `log`, and its request stands for the next… | `packages/agent-factory/src/wave/wave-task-steps.ts:267-279` |
| [`findTaskToRead`](#interface-findTaskToRead) | function | ×1 | ×4 | The task a reading action names: by its id, the start of it, or its key in a recent or open wave. The full id of a… | `packages/agent-factory/src/wave/wave-task-steps.ts:74-103` |
| [`hasLandedWithWave`](#interface-hasLandedWithWave) | function | ×1 | ×2 | Whether the task's commits are on the target with its wave's, though a squash or rebase left its branch with others. | `packages/agent-factory/src/wave/wave-task-steps.ts:400-402` |
| [`messageTask`](#interface-messageTask) | function | ×1 | ×2 | `tasks.message`: the checks, then the text said to the coder, then its wave poked. `speaker` absent: the factory's own… | `packages/agent-factory/src/wave/wave-task-steps.ts:358-363` |
| [`queueMessage`](#interface-queueMessage) | function | ×1 | ×1 | `tasks.message` to a wave's pending task: said into its coder's pool, where it waits until the task starts. | `packages/agent-factory/src/wave/wave-task-steps.ts:373-385` |
| [`removeTask`](#interface-removeTask) | function | ×1 | ×1 | `tasks.remove`: its branch and record deleted under the task lock, then its open wave poked, whose runner may rest… | `packages/agent-factory/src/wave/wave-task-steps.ts:408-425` |
| [`requireStarted`](#interface-requireStarted) | function | ×1 | ×3 | `found` as a task's record; a wave's pending task is refused. | `packages/agent-factory/src/wave/wave-task-steps.ts:118-121` |
| [`retryRestingTask`](#interface-retryRestingTask) | function | ×1 | ×1 | `tasks.retry` but the poke of its wave: the checks (blocked, cancelled or interrupted, continuable), the end of an… | `packages/agent-factory/src/wave/wave-task-steps.ts:336-346` |
| [`retryTask`](#interface-retryTask) | function | ×1 | ×1 | `tasks.retry` but its message: the checked retry, then its wave poked. | `packages/agent-factory/src/wave/wave-task-steps.ts:388-391` |
| [`speakerOf`](#interface-speakerOf) | function | ×1 | ×2 | Who speaks in a call by `sender`: without a calling session (`origin`) that is no orchestrator's, the owner. | `packages/agent-factory/src/wave/wave-task-steps.ts:352-355` |
| [`withTaskLock`](#interface-withTaskLock) | function | ×1 | ×1 | Runs `act` holding the task lock; a lock `act` handed to a runner stays with it. `check` runs first without the lock (a… | `packages/agent-factory/src/wave/wave-task-steps.ts:192-202` |
| [`PendingCancel`](#interface-PendingCancel) | interface | ×0 | ×0 | What `tasks.cancel` answers for a wave's pending task. | `packages/agent-factory/src/wave/wave-task-steps.ts:124-129` |
| [`PendingWaveTask`](#interface-PendingWaveTask) | type | ×0 | ×0 | A wave's task that has not started: its id, its key and its wave. | `packages/agent-factory/src/wave/wave-task-steps.ts:50` |
| [`QueuedMessage`](#interface-QueuedMessage) | interface | ×0 | ×0 | What `tasks.message` answers for a wave's pending task: its message waits until the task starts. | `packages/agent-factory/src/wave/wave-task-steps.ts:366-370` |
| [`findWaveTask`](#interface-findWaveTask) | function | ×0 | ×0 | The task of `wave` whose key is `name`, else whose id is or starts with it; `not_found` when the wave has none. | `packages/agent-factory/src/wave/wave-task-steps.ts:164-169` |
| [`requireAction`](#interface-requireAction) | function | ×0 | ×0 | Throws the task's refusal of `action`. `isWaveResuming`: its blocked wave is being retried and counts as building. | `packages/agent-factory/src/wave/wave-task-steps.ts:181-186` |
| [`requireNoOpenWaveCentral`](#interface-requireNoOpenWaveCentral) | function | ×0 | ×0 | Refuses a task outside a wave whose target is the central branch of a wave not merged or cancelled (invariant 13): the… | `packages/agent-factory/src/wave/wave-task-steps.ts:285-295` |

<a id="interface-cancelTask"></a>

**`cancelTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:209-229` · function · ×3 files · ×3 uses

```ts
export async function cancelTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<string[]>
```

Cancels a task (`tasks.cancel` after its state check) and pokes its wave; resolves once the final state is recorded:
`cancelled`, or `done` for a task that got there first; answers the task's scouts it could not cancel, each with its
error. After a throw the request stands and is completed later.

<a id="interface-findTask"></a>

**`findTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:113-115` · function · ×3 files · ×4 uses

```ts
export async function findTask(id: string): Promise<TaskRecord>
```

The task whose id is `id` or starts with it; a wave's pending task is refused.

<a id="interface-findTaskOrPending"></a>

**`findTaskOrPending`** · `packages/agent-factory/src/wave/wave-task-steps.ts:53-65` · function · ×3 files · ×5 uses

```ts
export async function findTaskOrPending(id: string): Promise<TaskRecord | PendingWaveTask>
```

The task whose id is `id` or starts with it: its record, else the first such pending task of the waves.

<a id="interface-isPending"></a>

**`isPending`** · `packages/agent-factory/src/wave/wave-task-steps.ts:67` · constant · ×3 files · ×6 uses

```ts
export const isPending
```

<a id="interface-namedTaskId"></a>

**`namedTaskId`** · `packages/agent-factory/src/wave/wave-task-steps.ts:172-178` · function · ×2 files · ×9 uses

```ts
export async function namedTaskId({ id, wave, key }: TaskName, action: string): Promise<string>
```

The id of the task `name` names, exactly one way; a name its wave lacks is `not_found`.

<a id="interface-startLoneTask"></a>

**`startLoneTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:431-445` · function · ×2 files · ×2 uses

```ts
export async function startLoneTask({
  cwd,
  target: givenTarget,
  ...input
}: Omit<LaunchInput, "target" | "beforeRecord"> & { overrides: StoredSettings; cwd: string | undefined; target?: string }): Promise<TaskView>
```

A task outside a wave launched on `target`, by default the branch checked out in `cwd` (`tasks.start`), once its
models are available; answers its view.

<a id="interface-wakeWave"></a>

**`wakeWave`** · `packages/agent-factory/src/wave/wave-task-steps.ts:301-307` · function · ×2 files · ×4 uses

```ts
export async function wakeWave(id: string, env: RunnerEnv | undefined, wake: (id: string, env: RunnerEnv | undefined) => Promise<unknown> = pokeWave): Promise<void>
```

Has the wave `id` looked at after an action on it, by default through a poke of its runner (`wake`). The action has
happened already, so a failure is logged and never thrown; it leaves only what the next poke or `waves.retry` sets right.

<a id="interface-MessageSender"></a>

**`MessageSender`** · `packages/agent-factory/src/wave/wave-task-steps.ts:349` · type · ×1 files · ×1 uses

```ts
export type MessageSender
```

Who calls `tasks.message`: the orchestrator through its `factory` tool, the owner or a supervisor through any other call.

<a id="interface-TaskName"></a>

**`TaskName`** · `packages/agent-factory/src/wave/wave-task-steps.ts:157-161` · interface · ×1 files · ×1 uses

```ts
export interface TaskName
```

A task as an action names it: by `id`, or by `wave` and its `key` or `id` in that wave (an orchestrator's call).

<a id="interface-cancelCheckedTask"></a>

**`cancelCheckedTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:394-397` · function · ×1 files · ×1 uses

```ts
export async function cancelCheckedTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<void>
```

`tasks.cancel` of a started task: its refusal, else cancelled.

<a id="interface-cancelPendingWaveTask"></a>

**`cancelPendingWaveTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:136-154` · function · ×1 files · ×1 uses

```ts
export async function cancelPendingWaveTask({ key, wave }: PendingWaveTask, env: RunnerEnv | undefined): Promise<PendingCancel>
```

Drops a wave's pending task in one compare-and-append: a `tasks` event with it `dropped`, and an `update` per task
whose `after` names it, with what it waited for in its place (`afterWithout`): none is stranded, and tasks sharing a
file keep their order. Then pokes the wave.

<a id="interface-completeRequestedCancel"></a>

**`completeRequestedCancel`** · `packages/agent-factory/src/wave/wave-task-steps.ts:262-264` · function · ×1 files · ×1 uses

```ts
export async function completeRequestedCancel(id: string): Promise<void>
```

Completes the cancel asked for the task `id`, if one is; the caller holds the task lock and no other runner lives.

<a id="interface-completeRequestedCancels"></a>

**`completeRequestedCancels`** · `packages/agent-factory/src/wave/wave-task-steps.ts:267-279` · function · ×1 files · ×1 uses

```ts
export async function completeRequestedCancels(ids: readonly string[], log: (text: string) => void): Promise<void>
```

Completes the cancels asked for the tasks `ids`; a failed one is told to `log`, and its request stands for the next call.

<a id="interface-findTaskToRead"></a>

**`findTaskToRead`** · `packages/agent-factory/src/wave/wave-task-steps.ts:74-103` · function · ×1 files · ×4 uses

```ts
export async function findTaskToRead(name: string): Promise<TaskRecord | PendingWaveTask>
```

The task a reading action names: by its id, the start of it, or its key in a recent or open wave. The full id of a
started task reads no wave. A text that fits several tasks is refused with each of them; one that fits none while a
wave cannot be read fails naming that wave.

<a id="interface-hasLandedWithWave"></a>

**`hasLandedWithWave`** · `packages/agent-factory/src/wave/wave-task-steps.ts:400-402` · function · ×1 files · ×2 uses

```ts
export function hasLandedWithWave(view: TaskView, waveStage: WaveStage | undefined): boolean
```

Whether the task's commits are on the target with its wave's, though a squash or rebase left its branch with others.

<a id="interface-messageTask"></a>

**`messageTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:358-363` · function · ×1 files · ×2 uses

```ts
export async function messageTask(record: TaskRecord, text: string, env: RunnerEnv | undefined, speaker?: Speaker, question?: string): Promise<void>
```

`tasks.message`: the checks, then the text said to the coder, then its wave poked. `speaker` absent: the factory's own word. `question`: as `sayToTask`.

<a id="interface-queueMessage"></a>

**`queueMessage`** · `packages/agent-factory/src/wave/wave-task-steps.ts:373-385` · function · ×1 files · ×1 uses

```ts
export async function queueMessage({ key, wave }: PendingWaveTask, text: string, env: RunnerEnv | undefined, speaker: Speaker): Promise<QueuedMessage>
```

`tasks.message` to a wave's pending task: said into its coder's pool, where it waits until the task starts.

<a id="interface-removeTask"></a>

**`removeTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:408-425` · function · ×1 files · ×1 uses

```ts
export async function removeTask(record: TaskRecord, force: boolean): Promise<{ removed: string; dropped: string | null }>
```

`tasks.remove`: its branch and record deleted under the task lock, then its open wave poked, whose runner may rest
because of the task; `dropped` what `force` dropped, or null.

<a id="interface-requireStarted"></a>

**`requireStarted`** · `packages/agent-factory/src/wave/wave-task-steps.ts:118-121` · function · ×1 files · ×3 uses

```ts
export function requireStarted(found: TaskRecord | PendingWaveTask): TaskRecord
```

`found` as a task's record; a wave's pending task is refused.

<a id="interface-retryRestingTask"></a>

**`retryRestingTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:336-346` · function · ×1 files · ×1 uses

```ts
export async function retryRestingTask(record: TaskRecord, env?: RunnerEnv, isWaveResuming = false): Promise<void>
```

`tasks.retry` but the poke of its wave: the checks (blocked, cancelled or interrupted, continuable),
the end of an earlier cancel's request, `/factory retry` to its session and the wait until its runner started. Throws the refusal, or that the runner did not
start, as a `FactoryError`. `waves.retry` retries its interrupted tasks through it and pokes the wave once.

<a id="interface-retryTask"></a>

**`retryTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:388-391` · function · ×1 files · ×1 uses

```ts
export async function retryTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<void>
```

`tasks.retry` but its message: the checked retry, then its wave poked.

<a id="interface-speakerOf"></a>

**`speakerOf`** · `packages/agent-factory/src/wave/wave-task-steps.ts:352-355` · function · ×1 files · ×2 uses

```ts
export function speakerOf(sender: MessageSender, origin: string | undefined): Speaker
```

Who speaks in a call by `sender`: without a calling session (`origin`) that is no orchestrator's, the owner.

<a id="interface-withTaskLock"></a>

**`withTaskLock`** · `packages/agent-factory/src/wave/wave-task-steps.ts:192-202` · function · ×1 files · ×1 uses

```ts
export async function withTaskLock<T>(record: TaskRecord, check: (view: TaskView) => Promise<void>, act: (view: TaskView) => Promise<T>): Promise<T>
```

Runs `act` holding the task lock; a lock `act` handed to a runner stays with it. `check` runs first without the lock
(a refusal names the state, not the lock) and again under it.

<a id="interface-PendingCancel"></a>

**`PendingCancel`** · `packages/agent-factory/src/wave/wave-task-steps.ts:124-129` · interface · ×0 files · ×0 uses

```ts
export interface PendingCancel
```

What `tasks.cancel` answers for a wave's pending task.

<a id="interface-PendingWaveTask"></a>

**`PendingWaveTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:50` · type · ×0 files · ×0 uses

```ts
export type PendingWaveTask
```

A wave's task that has not started: its id, its key and its wave.

<a id="interface-QueuedMessage"></a>

**`QueuedMessage`** · `packages/agent-factory/src/wave/wave-task-steps.ts:366-370` · interface · ×0 files · ×0 uses

```ts
export interface QueuedMessage
```

What `tasks.message` answers for a wave's pending task: its message waits until the task starts.

<a id="interface-findWaveTask"></a>

**`findWaveTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:164-169` · function · ×0 files · ×0 uses

```ts
export async function findWaveTask(wave: string, name: string): Promise<{ waveId: string; task: FoldedTask }>
```

The task of `wave` whose key is `name`, else whose id is or starts with it; `not_found` when the wave has none.

<a id="interface-requireAction"></a>

**`requireAction`** · `packages/agent-factory/src/wave/wave-task-steps.ts:181-186` · function · ×0 files · ×0 uses

```ts
export async function requireAction(record: TaskRecord, view: TaskView, action: TaskActionName, isWaveResuming = false): Promise<void>
```

Throws the task's refusal of `action`. `isWaveResuming`: its blocked wave is being retried and counts as building.

<a id="interface-requireNoOpenWaveCentral"></a>

**`requireNoOpenWaveCentral`** · `packages/agent-factory/src/wave/wave-task-steps.ts:285-295` · function · ×0 files · ×0 uses

```ts
export async function requireNoOpenWaveCentral(repo: string, target: string): Promise<void>
```

Refuses a task outside a wave whose target is the central branch of a wave not merged or cancelled (invariant 13): the wave
would neither wait for it nor watch it, and its gates and reviewer would see a change none of its tasks made.
