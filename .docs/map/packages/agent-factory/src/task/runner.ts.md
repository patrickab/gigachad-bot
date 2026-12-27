# `packages/agent-factory/src/task/runner.ts`

Background process that runs a task's agent for one command in a leased worktree until the task rests.
Entry: Detached runner process of a factory task, started as `bun runner.ts <taskId> ... <message>`

Whoever starts, answers or retries a task spawns this process, so the work outlives the caller. It leases a pi-slot (a reusable worktree with its environment ready), runs the agent there as a thread of the agent engine, then saves the work and frees the slot, or leaves the slot to its next user to save when saving failed. At the end it records a cancel asked for meanwhile and wakes the task's wave, the group of tasks it belongs to.

Consumes:
- Command line arguments: task id, session directory and id, inbox path, role and the message
- The task's record and session log; a `/factory start` message itself carries the settings and model of a first run
- Environment `FACTORY_TASK_WAVE` (wave to wake) and `FACTORY_TASK_LOCK` (lock to release)
- The task's change signal and the inbox file's stamp, polled every 250 ms, as the cue to read the session log

Provides:
- Exit code 0 for a completed run, also when a `/factory` command reported an error or a stop came, 1 for an agent that did not start, 2 for wrong arguments
- Run facts and an agent record for every launch
- Lines of the inbox and messages of the coder's pool reach the coder through the thread task flow while the runner lives
- A cancel requested for the task is completed as the runner ends, before the wave is woken and the lock released, so it holds even when the caller that asked has died; a failure is only logged

Invariants:
- Committing the task's work on its branch is tried before the slot's lease is released; protected paths are left out. After a failure, also a git operation in progress such as an open rebase, the slot is given up with the task still named as its holder, so its next lease tries to save the work first

State:
- Run progress is in the thread task flow's memory; the lasting state is the session log and the inbox with its offset file

Facts:
- An agent whose engine cannot be reached does not start: the reason goes to the runner's log and the runner exits 1
- This process drives the task's rounds itself through `thread-task.ts`
- Work in a checkout off the task's branch or in a rebase or merge is not committed here; the next lease of the slot keeps it under a ref
- A merged or cancelled wave is not woken: its cancel would otherwise start a new wave runner after stopping the old one
- Changed contracts of the task are appended to a message that starts the run, but not to one with an older release's sender line, which goes through the pool; a failed check is only logged

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](../agents/thread-launch.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](../pool/launch-record.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](tool-outbox.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](../wave/coder-seat.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runTaskCommand`](#interface-runTaskCommand) | function | ×0 | ×0 | Runs the message to the task's rest in a pi-slot, sending the lines of `inboxPath` meanwhile, and resolves with the… | `packages/agent-factory/src/task/runner.ts:86-221` |
| [`taskLaunch`](#interface-taskLaunch) | function | ×0 | ×0 | The task's settings and agents: the `/factory start` payload's in `message`, else the recorded `factory-task` entry's;… | `packages/agent-factory/src/task/runner.ts:64-68` |

<a id="interface-runTaskCommand"></a>

**`runTaskCommand`** · `packages/agent-factory/src/task/runner.ts:86-221` · function · ×0 files · ×0 uses

```ts
export async function runTaskCommand(taskId: string, sessionDir: string, sessionId: string, inboxPath: string, role: TaskRole, command: string): Promise<number>
```

Runs the message to the task's rest in a pi-slot, sending the lines of `inboxPath` meanwhile, and resolves with the
runner's exit code. The slot is freed only once the task's work is committed on its branch.

<a id="interface-taskLaunch"></a>

**`taskLaunch`** · `packages/agent-factory/src/task/runner.ts:64-68` · function · ×0 files · ×0 uses

```ts
export async function taskLaunch(sessionDir: string, sessionId: string, message: string): Promise<TaskLaunch | undefined>
```

The task's settings and agents: the `/factory start` payload's in `message`, else the recorded `factory-task` entry's; undefined before either.
