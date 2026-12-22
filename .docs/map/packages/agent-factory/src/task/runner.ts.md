# `packages/agent-factory/src/task/runner.ts`

The detached process that runs a task's Pi session for one message in a pi-slot, then releases the slot: `bun runner.ts…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runTaskCommand`](#interface-runTaskCommand) | function | ×0 | ×0 | Runs the message to the task's rest in a pi-slot, sending the lines of `inboxPath` meanwhile, and resolves with the… | `packages/agent-factory/src/task/runner.ts:85-372` |
| [`taskLaunch`](#interface-taskLaunch) | function | ×0 | ×0 | The task's settings and agents: the `/factory start` payload's in `message`, else the recorded `factory-task` entry's;… | `packages/agent-factory/src/task/runner.ts:63-67` |

<a id="interface-runTaskCommand"></a>

**`runTaskCommand`** · `packages/agent-factory/src/task/runner.ts:85-372` · function · ×0 files · ×0 uses

```ts
export async function runTaskCommand(taskId: string, sessionDir: string, sessionId: string, inboxPath: string, role: TaskRole, command: string): Promise<number>
```

Runs the message to the task's rest in a pi-slot, sending the lines of `inboxPath` meanwhile, and resolves with the
runner's exit code. The slot's lease is released only after the task's work is committed on its branch.

<a id="interface-taskLaunch"></a>

**`taskLaunch`** · `packages/agent-factory/src/task/runner.ts:63-67` · function · ×0 files · ×0 uses

```ts
export async function taskLaunch(sessionDir: string, sessionId: string, message: string): Promise<TaskLaunch | undefined>
```

The task's settings and agents: the `/factory start` payload's in `message`, else the recorded `factory-task` entry's; undefined before either.
