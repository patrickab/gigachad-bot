# `packages/agent-factory/src/task/launch.ts`

Starts factory tasks in the background, sends messages to their agents, and stops or deletes them.

A task is one coding agent working on its own branch, driven by a detached runner process. Actions and the wave scheduler start tasks here: branch first, then record, then runner, with the earlier steps undone when one fails. The factory's own later words reach the agent through its live runner, or through a new runner when the task is at rest; what people and agents say goes through the coder's message pool instead.

Consumes:
- Repository settings and the target branch's committed `factory.yaml`, without which no task starts
- The task lock, which the launching process holds with its launch mark and then passes to the runner process, and which marks it as alive
- The session file's state entries, which show whether a runner really started
- The factory root of the task's release: the live runner's of its wave, else the current release's

Provides:
- A started task whose runner wrote its first state, waits for a pi-slot or is still alive after 15 s, or an undone launch whose error gives the reason and names what could not be removed
- Message delivery at most once: a line put in the inbox goes out with this runner or the next, unless the task ended for good meanwhile, when it is taken back and refused; a line the task refuses as it goes out is lost
- The first message of a task's coder or documenter: file map, contracts and request, composed for the task's role (coder when none is stored)
- A stack commit: passed but unmerged changes put on a branch's tip without touching a worktree or ref
- Git helpers used across the factory: branch check, target check, worktree creation
- One error for a runner, a task's or a wave's, that did not start: the release's folder and the line of its output that states the error
- A task that merges a conflicting commit: the start payload carries that commit, the branch starts on the merge with its markers

Invariants:
- The record of a new task is written under the launch's lock and mark, before the runner starts: without a state, a runner or a launch it reads interrupted
- The runner reads the record first thing, so the record is written before it is spawned
- Deleting a task removes only its own branch, never another; its session file stays
- A task outside a wave always runs in the fast lane
- Every start of a task's or wave's runner heads its output in the appended log with a line of its own: the error of a failed start is looked for only below the latest one

State:
- `<id>.inbox` in the tasks directory: one JSON line per message for the live runner, with `<inbox>.read` as how far it was sent

Facts:
- Deleting a task throws and keeps its record only when the branch is still there afterwards; other leftovers are logged and the removal goes on
- A failed launch whose task files cannot be removed leaves the task listed as interrupted
- A runner that is still alive after 15 s, or waits for a pi-slot, counts as started although it wrote no state
- During a merge the runner sends nothing: a new message is refused, one already in the inbox waits there
- A done task outside a wave runs again on a message; one in a wave refuses it
- A runner may close its run just before a line arrives, so the sender waits and otherwise delivers the line with a new runner
- Coders think at medium unless told otherwise, so a user's own high Pi default does not apply to tasks
- Worktree creation prefers the `agent-worktree` tool when it is on PATH, else plain `git worktree add`
- Messages from a pool come through here only for a runner of an older release, which cannot fetch them (`wave/older-coders.ts`)
- A user's Pi that holds the task's lock is no runner although its arguments may name the session: it is neither stopped nor given inbox lines, and a message through here answers `busy`

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/central-worktree/fork.ts`](../central-worktree/fork.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](../central-worktree/sync.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/graph-apply.ts`](../plan/graph-apply.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](../plan/link-changes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](../plan/plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](core-test-kit.ts.md)
- [`packages/agent-factory/src/task/landing-commit.ts`](landing-commit.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/older-coders.ts`](../wave/older-coders.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](../wave/wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](../wave/wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)
- [`packages/agent-factory/src/workspace/config-form.ts`](../workspace/config-form.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RunnerEnv`](../base/spawn.ts.md#interface-RunnerEnv) | re-export | ×16 | ×41 | from packages/agent-factory/src/base/spawn.ts | `packages/agent-factory/src/task/launch.ts:45` |
| [`localBranchExists`](#interface-localBranchExists) | function | ×9 | ×17 |  | `packages/agent-factory/src/task/launch.ts:47-50` |
| [`liveRunners`](#interface-liveRunners) | function | ×8 | ×9 | The task's live runner: the holder of its lock (`lockRunner`), named by the task's session id, but no user's Pi; as a… | `packages/agent-factory/src/task/launch.ts:437-440` |
| [`messageTask`](#interface-messageTask) | function | ×5 | ×5 | The text `text` for the task's coder, past its message pool. A live runner holds the task: one line in its inbox, which… | `packages/agent-factory/src/task/launch.ts:367-429` |
| [`requireTarget`](#interface-requireTarget) | function | ×5 | ×5 | Refuses a `branch` that does not exist in `repo` or holds no committed `factory.yaml`. | `packages/agent-factory/src/task/launch.ts:53-58` |
| [`DONE_REFUSAL`](#interface-DONE_REFUSAL) | constant | ×3 | ×3 | A done task of a wave takes no message: more work for the wave is `waves.add`; a cancelled one keeps what it did. | `packages/agent-factory/src/task/launch.ts:352` |
| [`LaunchInput`](#interface-LaunchInput) | interface | ×3 | ×3 |  | `packages/agent-factory/src/task/launch.ts:146-191` |
| [`deleteTask`](#interface-deleteTask) | function | ×3 | ×3 | Removes the task's own branch (through git), its record, its runner log, its lock and its inbox. The session file stays. | `packages/agent-factory/src/task/launch.ts:473-482` |
| [`stopRunners`](#interface-stopRunners) | function | ×3 | ×3 | Ends the task's runners (SIGTERM: the runner aborts its run and frees its pi-slot). | `packages/agent-factory/src/task/launch.ts:443-445` |
| [`MERGING_REFUSAL`](#interface-MERGING_REFUSAL) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/launch.ts:350` |
| [`RUNNER_START_WAIT_MS`](#interface-RUNNER_START_WAIT_MS) | constant | ×2 | ×2 | How long a start, or a retry of an interrupted task, waits for its runner to write a state or end; a wave's start for… | `packages/agent-factory/src/task/launch.ts:43` |
| [`STACK_SUBJECT`](#interface-STACK_SUBJECT) | constant | ×2 | ×2 | Start of every stack commit's subject. | `packages/agent-factory/src/task/launch.ts:129` |
| [`coderFirstMessage`](#interface-coderFirstMessage) | function | ×2 | ×2 | The coder's first message (`context-launcher.ts`): the map of the task's files, its contracts, the request under `##… | `packages/agent-factory/src/task/launch.ts:122-126` |
| [`launchTask`](#interface-launchTask) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/launch.ts:193-272` |
| [`refusesDone`](#interface-refusesDone) | constant | ×2 | ×2 | The one rule for a message to a done task, sent by an action or typed into its session: refused in a wave, else it runs… | `packages/agent-factory/src/task/launch.ts:354` |
| [`sendCommand`](#interface-sendCommand) | function | ×2 | ×2 | Starts `bun runner.ts` of the task's factory root (`taskFactoryRoot`) for `message` (`startLoggedRunner`), output… | `packages/agent-factory/src/task/launch.ts:326-343` |
| [`worktreeOfBranch`](#interface-worktreeOfBranch) | function | ×2 | ×2 | The path of the worktree that has `branch` checked out, if any. | `packages/agent-factory/src/task/launch.ts:78-86` |
| [`UnmergedWork`](#interface-UnmergedWork) | interface | ×1 | ×1 | What removing the task would drop: commits on its branch that `target` lacks. | `packages/agent-factory/src/task/launch.ts:448-450` |
| [`createWorktree`](#interface-createWorktree) | function | ×1 | ×1 | The new worktree's path. A failure removes what the attempt left (a worktree on `name`, the branch `name`) and names… | `packages/agent-factory/src/task/launch.ts:100-116` |
| [`requireRunnerStarted`](#interface-requireRunnerStarted) | function | ×1 | ×1 | After a command that starts the task's runner: waits until the session has more than `statesBefore` `factory-state`… | `packages/agent-factory/src/task/launch.ts:306-318` |
| [`runnerStartFailure`](#interface-runnerStartFailure) | function | ×1 | ×2 | A runner of `what` that did not start from the factory root `root`: `reason`, else the error its latest start logged at… | `packages/agent-factory/src/task/launch.ts:296-299` |
| [`stackCommit`](#interface-stackCommit) | function | ×1 | ×1 | One commit on the tip of `branch` holding every passed change (`base` commit -> `tree`) merged in, in order, each by a… | `packages/agent-factory/src/task/launch.ts:135-144` |
| [`startLoggedRunner`](#interface-startLoggedRunner) | function | ×1 | ×1 | `startRunner` with this start's output under a heading of its own in the log. | `packages/agent-factory/src/task/launch.ts:278-286` |
| [`storedStartPayload`](#interface-storedStartPayload) | function | ×1 | ×1 | What the task's stored start command would start it with. | `packages/agent-factory/src/task/launch.ts:68-70` |
| [`unmergedWork`](#interface-unmergedWork) | function | ×1 | ×1 | The task's unmerged work. Without a `target` (the task never recorded one) its commits are those no other local branch… | `packages/agent-factory/src/task/launch.ts:456-467` |
| [`DEFAULT_CODER_THINKING`](#interface-DEFAULT_CODER_THINKING) | constant | ×0 | ×0 | A coder's thinking level unless its task names one: not Pi's own default, which a user may set high for their own… | `packages/agent-factory/src/task/launch.ts:38` |
| [`taskInboxPath`](#interface-taskInboxPath) | function | ×0 | ×0 | The messages for a task's live runner, one JSON `{"text"}` per line; the runner stores how far it sent them in… | `packages/agent-factory/src/task/launch.ts:346-348` |

<a id="interface-RunnerEnv"></a>

**`RunnerEnv`** · `packages/agent-factory/src/task/launch.ts:45` · re-export · ×16 files · ×41 uses

Defined in [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md#interface-RunnerEnv)

<a id="interface-localBranchExists"></a>

**`localBranchExists`** · `packages/agent-factory/src/task/launch.ts:47-50` · function · ×9 files · ×17 uses

```ts
export async function localBranchExists(repo: string, branch: string): Promise<boolean>
```

<a id="interface-liveRunners"></a>

**`liveRunners`** · `packages/agent-factory/src/task/launch.ts:437-440` · function · ×8 files · ×9 uses

```ts
export async function liveRunners(record: Pick<TaskRecord, "id" | "sessionId">): Promise<number[]>
```

The task's live runner: the holder of its lock (`lockRunner`), named by the task's session id, but no user's Pi; as a list.

<a id="interface-messageTask"></a>

**`messageTask`** · `packages/agent-factory/src/task/launch.ts:367-429` · function · ×5 files · ×5 uses

```ts
export async function messageTask(record: TaskRecord, text: string, env?: RunnerEnv): Promise<void>
```

The text `text` for the task's coder, past its message pool. A live runner holds the task: one line in its inbox, which it sends to Pi as a
follow-up. A runner that closed its run before the line came ends without sending it, so this waits until the
line is sent or the runner is gone, and then delivers it itself. With no runner (at rest, interrupted, or ended with
lines unsent): takes the task lock and starts a runner with `env` and the first unsent inbox line as its prompt, else
`text`, the lock handed to it; that runner sends the lines after it. While the task merges the runner sends nothing but
keeps Pi open for a line it holds, so a line already in the inbox is left there and the call returns. Refuses
(`refused`, one sentence) while the task merges (line not yet appended), before it has a state, or when it is final
(a line appended meanwhile is taken back), a `busy` FactoryError while another holds its lock; a line already
appended is never refused, it goes with the next runner. A done task outside a wave is not final here: it runs again.

<a id="interface-requireTarget"></a>

**`requireTarget`** · `packages/agent-factory/src/task/launch.ts:53-58` · function · ×5 files · ×5 uses

```ts
export async function requireTarget(repo: string, branch: string): Promise<void>
```

Refuses a `branch` that does not exist in `repo` or holds no committed `factory.yaml`.

<a id="interface-DONE_REFUSAL"></a>

**`DONE_REFUSAL`** · `packages/agent-factory/src/task/launch.ts:352` · constant · ×3 files · ×3 uses

```ts
export const DONE_REFUSAL
```

A done task of a wave takes no message: more work for the wave is `waves.add`; a cancelled one keeps what it did.

<a id="interface-LaunchInput"></a>

**`LaunchInput`** · `packages/agent-factory/src/task/launch.ts:146-191` · interface · ×3 files · ×3 uses

```ts
export interface LaunchInput
```

<a id="interface-deleteTask"></a>

**`deleteTask`** · `packages/agent-factory/src/task/launch.ts:473-482` · function · ×3 files · ×3 uses

```ts
export async function deleteTask(record: TaskRecord): Promise<void>
```

Removes the task's own branch (through git), its record,
its runner log, its lock and its inbox. The session file stays.

<a id="interface-stopRunners"></a>

**`stopRunners`** · `packages/agent-factory/src/task/launch.ts:443-445` · function · ×3 files · ×3 uses

```ts
export function stopRunners(record: Pick<TaskRecord, "id" | "sessionId">): Promise<void>
```

Ends the task's runners (SIGTERM: the runner aborts its run and frees its pi-slot).

<a id="interface-MERGING_REFUSAL"></a>

**`MERGING_REFUSAL`** · `packages/agent-factory/src/task/launch.ts:350` · constant · ×2 files · ×2 uses

```ts
export const MERGING_REFUSAL
```

<a id="interface-RUNNER_START_WAIT_MS"></a>

**`RUNNER_START_WAIT_MS`** · `packages/agent-factory/src/task/launch.ts:43` · constant · ×2 files · ×2 uses

```ts
export const RUNNER_START_WAIT_MS
```

How long a start, or a retry of an interrupted task, waits for its runner to write a state or end; a wave's start for its runner to look at it.

<a id="interface-STACK_SUBJECT"></a>

**`STACK_SUBJECT`** · `packages/agent-factory/src/task/launch.ts:129` · constant · ×2 files · ×2 uses

```ts
export const STACK_SUBJECT
```

Start of every stack commit's subject.

<a id="interface-coderFirstMessage"></a>

**`coderFirstMessage`** · `packages/agent-factory/src/task/launch.ts:122-126` · function · ×2 files · ×2 uses

```ts
export async function coderFirstMessage(payload: StartPayload, cwd: string): Promise<{ text: string; parts: ContextPartRecord[]; delivered: DeliveredOverview[] }>
```

The coder's first message (`context-launcher.ts`): the map of the task's files, its contracts, the request under
`## Your task`, and the overviews it delivered. Built in the coder's session, so the map never goes into the task record.

<a id="interface-launchTask"></a>

**`launchTask`** · `packages/agent-factory/src/task/launch.ts:193-272` · function · ×2 files · ×2 uses

```ts
export async function launchTask(input: LaunchInput): Promise<TaskRecord>
```

<a id="interface-refusesDone"></a>

**`refusesDone`** · `packages/agent-factory/src/task/launch.ts:354` · constant · ×2 files · ×2 uses

```ts
export const refusesDone
```

The one rule for a message to a done task, sent by an action or typed into its session: refused in a wave, else it runs again.

<a id="interface-sendCommand"></a>

**`sendCommand`** · `packages/agent-factory/src/task/launch.ts:326-343` · function · ×2 files · ×2 uses

```ts
export async function sendCommand(record: TaskRecord, message: string, env: RunnerEnv = process.env): Promise<void>
```

Starts `bun runner.ts` of the task's factory root (`taskFactoryRoot`) for `message` (`startLoggedRunner`), output appended
to the task's log, with `env` (default `process.env`) plus the lock path, the task's wave (`AGENT_VALUE.taskWave`, which the
runner pokes when it ends with the task at rest). The caller holds the task lock (`lockTask`): it passes to the
runner, which removes it when it exits.

<a id="interface-worktreeOfBranch"></a>

**`worktreeOfBranch`** · `packages/agent-factory/src/task/launch.ts:78-86` · function · ×2 files · ×2 uses

```ts
export async function worktreeOfBranch(repo: string, branch: string): Promise<string | undefined>
```

The path of the worktree that has `branch` checked out, if any.

<a id="interface-UnmergedWork"></a>

**`UnmergedWork`** · `packages/agent-factory/src/task/launch.ts:448-450` · interface · ×1 files · ×1 uses

```ts
export interface UnmergedWork
```

What removing the task would drop: commits on its branch that `target` lacks.

<a id="interface-createWorktree"></a>

**`createWorktree`** · `packages/agent-factory/src/task/launch.ts:100-116` · function · ×1 files · ×1 uses

```ts
export async function createWorktree(exec: Exec, repo: string, name: string, base: string): Promise<string>
```

The new worktree's path. A failure removes what the attempt left (a worktree on `name`, the branch `name`) and names what stays.

<a id="interface-requireRunnerStarted"></a>

**`requireRunnerStarted`** · `packages/agent-factory/src/task/launch.ts:306-318` · function · ×1 files · ×1 uses

```ts
export async function requireRunnerStarted(record: TaskRecord, statesBefore: number, signal?: AbortSignal): Promise<void>
```

After a command that starts the task's runner: waits until the session has more than `statesBefore` `factory-state`
entries (the runner runs) or the runner ended without one (`failed`, `runnerStartFailure`). A runner still
alive after `RUNNER_START_WAIT_MS` or waiting for a pi-slot counts as started; `signal` ends the wait.

<a id="interface-runnerStartFailure"></a>

**`runnerStartFailure`** · `packages/agent-factory/src/task/launch.ts:296-299` · function · ×1 files · ×2 uses

```ts
export async function runnerStartFailure(what: string, root: string, logPath: string, reason?: string): Promise<FactoryError>
```

A runner of `what` that did not start from the factory root `root`: `reason`, else the error its latest start logged at `logPath`.

<a id="interface-stackCommit"></a>

**`stackCommit`** · `packages/agent-factory/src/task/launch.ts:135-144` · function · ×1 files · ×1 uses

```ts
export async function stackCommit(exec: Exec, repo: string, branch: string, changes: readonly { base: string; tree: string }[]): Promise<string | null>
```

One commit on the tip of `branch` holding every passed change (`base` commit -> `tree`) merged in, in order, each
by a three-way merge from its `base`; null at the first conflict. Touches no worktree and no ref.

<a id="interface-startLoggedRunner"></a>

**`startLoggedRunner`** · `packages/agent-factory/src/task/launch.ts:278-286` · function · ×1 files · ×1 uses

```ts
export async function startLoggedRunner(runner: Parameters<typeof startRunner>[0]): Promise<void>
```

`startRunner` with this start's output under a heading of its own in the log.

<a id="interface-storedStartPayload"></a>

**`storedStartPayload`** · `packages/agent-factory/src/task/launch.ts:68-70` · function · ×1 files · ×1 uses

```ts
export async function storedStartPayload(record: Pick<TaskRecord, "id" | "start">): Promise<StartPayload>
```

What the task's stored start command would start it with.

<a id="interface-unmergedWork"></a>

**`unmergedWork`** · `packages/agent-factory/src/task/launch.ts:456-467` · function · ×1 files · ×1 uses

```ts
export async function unmergedWork(record: TaskRecord, target: string | undefined): Promise<UnmergedWork>
```

The task's unmerged work. Without a `target` (the task never recorded one) its commits are those no other local
branch has.

<a id="interface-DEFAULT_CODER_THINKING"></a>

**`DEFAULT_CODER_THINKING`** · `packages/agent-factory/src/task/launch.ts:38` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_CODER_THINKING: ThinkingLevel
```

A coder's thinking level unless its task names one: not Pi's own default, which a user may set high for their own sessions.

<a id="interface-taskInboxPath"></a>

**`taskInboxPath`** · `packages/agent-factory/src/task/launch.ts:346-348` · function · ×0 files · ×0 uses

```ts
export function taskInboxPath(id: string): string
```

The messages for a task's live runner, one JSON `{"text"}` per line; the runner stores how far it sent them in `<inbox>.read`.
