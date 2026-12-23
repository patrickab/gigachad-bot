# `packages/agent-factory/src/task/launch.ts`

Starts a factory task without an interactive session, and sends its session more messages.

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](../pi/agent-values.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](core-test-kit.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](../wave/wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](../wave/wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](../wave/wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RunnerEnv`](../base/spawn.ts.md#interface-RunnerEnv) | re-export | ×14 | ×30 | from packages/agent-factory/src/base/spawn.ts | `packages/agent-factory/src/task/launch.ts:42` |
| [`liveRunners`](#interface-liveRunners) | function | ×6 | ×6 | The task's live runner: the holder of its lock (`lockRunner`), named by the task's session id; as a list. | `packages/agent-factory/src/task/launch.ts:386-389` |
| [`localBranchExists`](#interface-localBranchExists) | function | ×5 | ×5 |  | `packages/agent-factory/src/task/launch.ts:44-47` |
| [`messageTask`](#interface-messageTask) | function | ×5 | ×5 | A message for the task's coder. A live runner holds the task: one line in its inbox, which it sends to Pi as a… | `packages/agent-factory/src/task/launch.ts:320-378` |
| [`requireTarget`](#interface-requireTarget) | function | ×4 | ×4 | Refuses a `branch` that does not exist in `repo` or holds no committed `factory.yaml`. | `packages/agent-factory/src/task/launch.ts:50-55` |
| [`stopRunners`](#interface-stopRunners) | function | ×4 | ×4 | Ends the task's runners (SIGTERM: the runner aborts its run and frees its pi-slot). | `packages/agent-factory/src/task/launch.ts:392-394` |
| [`DONE_REFUSAL`](#interface-DONE_REFUSAL) | constant | ×3 | ×3 | A done task of a wave takes no message: more work for the wave is `waves.add`; a cancelled one keeps what it did. | `packages/agent-factory/src/task/launch.ts:305` |
| [`deleteTask`](#interface-deleteTask) | function | ×3 | ×3 | Removes the task's own branch (through git), its record, its runner log, its lock and its inbox. The session file stays. | `packages/agent-factory/src/task/launch.ts:422-429` |
| [`refusesDone`](#interface-refusesDone) | constant | ×3 | ×3 | The one rule for a message to a done task, sent by an action or typed into its session: refused in a wave, else it runs… | `packages/agent-factory/src/task/launch.ts:307` |
| [`MERGING_REFUSAL`](#interface-MERGING_REFUSAL) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/launch.ts:303` |
| [`TASK_ID_VALUE`](#interface-TASK_ID_VALUE) | constant | ×2 | ×2 | The thread record value naming a coder thread's task id: its tools find their task by `readTask(value)`. | `packages/agent-factory/src/task/launch.ts:33` |
| [`TASK_WAVE_ENV`](#interface-TASK_WAVE_ENV) | constant | ×2 | ×2 | The env var naming a wave task's wave to its runner, which pokes that wave when it ends with the task at rest. | `packages/agent-factory/src/task/launch.ts:31` |
| [`launchTask`](#interface-launchTask) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/launch.ts:181-255` |
| [`sendCommand`](#interface-sendCommand) | function | ×2 | ×2 | Starts `bun runner.ts` for `message` (`startRunner`), output appended to the task's log, with `env` (default… | `packages/agent-factory/src/task/launch.ts:283-296` |
| [`stackCommit`](#interface-stackCommit) | function | ×2 | ×2 | One commit on the tip of `branch` holding every reviewed change (`base` commit -> `tree`) merged in, in order, each by… | `packages/agent-factory/src/task/launch.ts:125-134` |
| [`LaunchInput`](#interface-LaunchInput) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/launch.ts:136-179` |
| [`STACK_SUBJECT`](#interface-STACK_SUBJECT) | constant | ×1 | ×1 | Start of every stack commit's subject. | `packages/agent-factory/src/task/launch.ts:119` |
| [`UnmergedWork`](#interface-UnmergedWork) | interface | ×1 | ×1 | What removing the task would drop: commits on its branch that `target` lacks. | `packages/agent-factory/src/task/launch.ts:397-399` |
| [`coderFirstMessage`](#interface-coderFirstMessage) | function | ×1 | ×1 | The coder's first message (`context-launcher.ts`): the map of the task's files, its contracts, the request under `##… | `packages/agent-factory/src/task/launch.ts:112-116` |
| [`createWorktree`](#interface-createWorktree) | function | ×1 | ×1 | The new worktree's path. A failure removes what the attempt left (a worktree on `name`, the branch `name`). | `packages/agent-factory/src/task/launch.ts:89-106` |
| [`requireRunnerStarted`](#interface-requireRunnerStarted) | function | ×1 | ×2 | After a command that starts the task's runner: waits until the session has more than `statesBefore` `factory-state`… | `packages/agent-factory/src/task/launch.ts:262-275` |
| [`unmergedWork`](#interface-unmergedWork) | function | ×1 | ×1 | The task's unmerged work. Without a `target` (the task never recorded one) its commits are those no other local branch… | `packages/agent-factory/src/task/launch.ts:405-416` |
| [`DEFAULT_CODER_THINKING`](#interface-DEFAULT_CODER_THINKING) | constant | ×0 | ×0 | A coder's thinking level unless its task names one: not Pi's own default, which a user may set high for their own… | `packages/agent-factory/src/task/launch.ts:28` |
| [`taskInboxPath`](#interface-taskInboxPath) | function | ×0 | ×0 | The messages for a task's live runner, one JSON `{"text"}` per line; the runner stores how far it sent them in… | `packages/agent-factory/src/task/launch.ts:299-301` |

<a id="interface-RunnerEnv"></a>

**`RunnerEnv`** · `packages/agent-factory/src/task/launch.ts:42` · re-export · ×14 files · ×30 uses

Defined in [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md#interface-RunnerEnv)

<a id="interface-liveRunners"></a>

**`liveRunners`** · `packages/agent-factory/src/task/launch.ts:386-389` · function · ×6 files · ×6 uses

```ts
export async function liveRunners(record: Pick<TaskRecord, "id" | "sessionId">): Promise<number[]>
```

The task's live runner: the holder of its lock (`lockRunner`), named by the task's session id; as a list.

<a id="interface-localBranchExists"></a>

**`localBranchExists`** · `packages/agent-factory/src/task/launch.ts:44-47` · function · ×5 files · ×5 uses

```ts
export async function localBranchExists(repo: string, branch: string): Promise<boolean>
```

<a id="interface-messageTask"></a>

**`messageTask`** · `packages/agent-factory/src/task/launch.ts:320-378` · function · ×5 files · ×5 uses

```ts
export async function messageTask(record: TaskRecord, text: string, env?: RunnerEnv): Promise<void>
```

A message for the task's coder. A live runner holds the task: one line in its inbox, which it sends to Pi as a
follow-up. A runner that closed its run before the line came ends without sending it, so this waits until the
line is sent or the runner is gone, and then delivers it itself. With no runner (at rest, interrupted, or ended with
lines unsent): takes the task lock and starts a runner with `env` and the first unsent inbox line as its prompt, else
`text`, the lock handed to it; that runner sends the lines after it. While the task merges the runner sends nothing but
keeps Pi open for a line it holds, so a line already in the inbox is left there and the call returns. Refuses
(`refused`, one sentence) while the task merges (line not yet appended), before it has a state, or when it is final
(a line appended meanwhile is taken back), a `busy` FactoryError while another holds its lock; a line already
appended is never refused, it goes with the next runner. A done task outside a wave is not final here: it runs again.

<a id="interface-requireTarget"></a>

**`requireTarget`** · `packages/agent-factory/src/task/launch.ts:50-55` · function · ×4 files · ×4 uses

```ts
export async function requireTarget(repo: string, branch: string): Promise<void>
```

Refuses a `branch` that does not exist in `repo` or holds no committed `factory.yaml`.

<a id="interface-stopRunners"></a>

**`stopRunners`** · `packages/agent-factory/src/task/launch.ts:392-394` · function · ×4 files · ×4 uses

```ts
export function stopRunners(record: Pick<TaskRecord, "id" | "sessionId">): Promise<void>
```

Ends the task's runners (SIGTERM: the runner aborts its run and frees its pi-slot).

<a id="interface-DONE_REFUSAL"></a>

**`DONE_REFUSAL`** · `packages/agent-factory/src/task/launch.ts:305` · constant · ×3 files · ×3 uses

```ts
export const DONE_REFUSAL
```

A done task of a wave takes no message: more work for the wave is `waves.add`; a cancelled one keeps what it did.

<a id="interface-deleteTask"></a>

**`deleteTask`** · `packages/agent-factory/src/task/launch.ts:422-429` · function · ×3 files · ×3 uses

```ts
export async function deleteTask(record: TaskRecord): Promise<void>
```

Removes the task's own branch (through git), its record,
its runner log, its lock and its inbox. The session file stays.

<a id="interface-refusesDone"></a>

**`refusesDone`** · `packages/agent-factory/src/task/launch.ts:307` · constant · ×3 files · ×3 uses

```ts
export const refusesDone
```

The one rule for a message to a done task, sent by an action or typed into its session: refused in a wave, else it runs again.

<a id="interface-MERGING_REFUSAL"></a>

**`MERGING_REFUSAL`** · `packages/agent-factory/src/task/launch.ts:303` · constant · ×2 files · ×2 uses

```ts
export const MERGING_REFUSAL
```

<a id="interface-TASK_ID_VALUE"></a>

**`TASK_ID_VALUE`** · `packages/agent-factory/src/task/launch.ts:33` · constant · ×2 files · ×2 uses

```ts
export const TASK_ID_VALUE
```

The thread record value naming a coder thread's task id: its tools find their task by `readTask(value)`.

<a id="interface-TASK_WAVE_ENV"></a>

**`TASK_WAVE_ENV`** · `packages/agent-factory/src/task/launch.ts:31` · constant · ×2 files · ×2 uses

```ts
export const TASK_WAVE_ENV
```

The env var naming a wave task's wave to its runner, which pokes that wave when it ends with the task at rest.

<a id="interface-launchTask"></a>

**`launchTask`** · `packages/agent-factory/src/task/launch.ts:181-255` · function · ×2 files · ×2 uses

```ts
export async function launchTask(input: LaunchInput): Promise<TaskRecord>
```

<a id="interface-sendCommand"></a>

**`sendCommand`** · `packages/agent-factory/src/task/launch.ts:283-296` · function · ×2 files · ×2 uses

```ts
export async function sendCommand(record: TaskRecord, message: string, env: RunnerEnv = process.env): Promise<void>
```

Starts `bun runner.ts` for `message` (`startRunner`), output appended to the task's log, with `env` (default
`process.env`) plus the lock path, the task's wave (`TASK_WAVE_ENV`, which the runner pokes when it ends with the
task at rest). The caller holds the task lock
(`lockTask`): it passes to the runner, which removes it when it exits.

<a id="interface-stackCommit"></a>

**`stackCommit`** · `packages/agent-factory/src/task/launch.ts:125-134` · function · ×2 files · ×2 uses

```ts
export async function stackCommit(exec: Exec, repo: string, branch: string, changes: readonly { base: string; tree: string }[]): Promise<string | null>
```

One commit on the tip of `branch` holding every reviewed change (`base` commit -> `tree`) merged in, in order, each
by a three-way merge from its `base`; null at the first conflict. Touches no worktree and no ref.

<a id="interface-LaunchInput"></a>

**`LaunchInput`** · `packages/agent-factory/src/task/launch.ts:136-179` · interface · ×1 files · ×1 uses

```ts
export interface LaunchInput
```

<a id="interface-STACK_SUBJECT"></a>

**`STACK_SUBJECT`** · `packages/agent-factory/src/task/launch.ts:119` · constant · ×1 files · ×1 uses

```ts
export const STACK_SUBJECT
```

Start of every stack commit's subject.

<a id="interface-UnmergedWork"></a>

**`UnmergedWork`** · `packages/agent-factory/src/task/launch.ts:397-399` · interface · ×1 files · ×1 uses

```ts
export interface UnmergedWork
```

What removing the task would drop: commits on its branch that `target` lacks.

<a id="interface-coderFirstMessage"></a>

**`coderFirstMessage`** · `packages/agent-factory/src/task/launch.ts:112-116` · function · ×1 files · ×1 uses

```ts
export async function coderFirstMessage(payload: StartPayload, cwd: string): Promise<{ text: string; parts: ContextPartRecord[]; delivered: DeliveredOverview[] }>
```

The coder's first message (`context-launcher.ts`): the map of the task's files, its contracts, the request under
`## Your task`, and the overviews it delivered. Built in the coder's session, so the map never goes into the task record.

<a id="interface-createWorktree"></a>

**`createWorktree`** · `packages/agent-factory/src/task/launch.ts:89-106` · function · ×1 files · ×1 uses

```ts
export async function createWorktree(exec: Exec, repo: string, name: string, base: string): Promise<string>
```

The new worktree's path. A failure removes what the attempt left (a worktree on `name`, the branch `name`).

<a id="interface-requireRunnerStarted"></a>

**`requireRunnerStarted`** · `packages/agent-factory/src/task/launch.ts:262-275` · function · ×1 files · ×2 uses

```ts
export async function requireRunnerStarted(record: TaskRecord, statesBefore: number, signal?: AbortSignal): Promise<void>
```

After a command that starts the task's runner: waits until the session has more than `statesBefore` `factory-state`
entries (the runner runs) or the runner ended without one (`failed`, naming the last line of its log). A runner still
alive after `RUNNER_START_WAIT_MS` or waiting for a pi-slot counts as started; `signal` ends the wait.

<a id="interface-unmergedWork"></a>

**`unmergedWork`** · `packages/agent-factory/src/task/launch.ts:405-416` · function · ×1 files · ×1 uses

```ts
export async function unmergedWork(record: TaskRecord, target: string | undefined): Promise<UnmergedWork>
```

The task's unmerged work. Without a `target` (the task never recorded one) its commits are those no other local
branch has.

<a id="interface-DEFAULT_CODER_THINKING"></a>

**`DEFAULT_CODER_THINKING`** · `packages/agent-factory/src/task/launch.ts:28` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_CODER_THINKING: ThinkingLevel
```

A coder's thinking level unless its task names one: not Pi's own default, which a user may set high for their own sessions.

<a id="interface-taskInboxPath"></a>

**`taskInboxPath`** · `packages/agent-factory/src/task/launch.ts:299-301` · function · ×0 files · ×0 uses

```ts
export function taskInboxPath(id: string): string
```

The messages for a task's live runner, one JSON `{"text"}` per line; the runner stores how far it sent them in `<inbox>.read`.
