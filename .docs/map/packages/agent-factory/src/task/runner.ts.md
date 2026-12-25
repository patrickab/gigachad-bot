# `packages/agent-factory/src/task/runner.ts`

Background process that runs a task's agent for one message in a leased worktree until the task rests.
Entry: Detached runner process of a factory task, started as `bun runner.ts <taskId> ... <message>`

Whoever starts, answers or retries a task spawns this process, so the work outlives the caller. It leases a pi-slot (a reusable worktree with its environment ready), runs the agent there on Pi or on the agent engine, feeds it messages that arrive meanwhile, then saves the work and frees the slot, or leaves the slot to its next user to save when saving failed. At the end it wakes the task's wave, the group of tasks it belongs to.

Consumes:
- Command line arguments: task id, session directory and id, inbox path, role and the message
- The task's record and session log; a `/factory start` message itself carries the settings and model of a first run
- The agent's way, decided from its session, its wave and the machine's setting
- Environment `FACTORY_TASK_WAVE` (wave to wake) and `FACTORY_TASK_LOCK` (lock to release)
- The task's change signal and the inbox file's stamp, polled every 250 ms, as the cue to read the session log

Provides:
- Exit code 0 for a completed run, also when a `/factory` command reported an error or a stop came while it waited for a slot, 1 for a refused or lost one or an agent that did not start, 2 for wrong arguments
- Run facts and an agent record for every launch
- Messages in the inbox reach the coder, each at most once: as follow-ups on Pi

Invariants:
- Committing the task's work on its branch is tried before the slot's lease is released; protected paths are left out. After a failure, also a git operation in progress such as an open rebase, the slot is given up with the task still named as its holder, so its next lease tries to save the work first
- The inbox offset is stored before the lines are sent, so no line goes out twice
- Unless it was stopped, lost or refused, or its `/factory` command reported an error, the run ends only when the agent is idle, no inbox line is unsent and the task rests, after a message, a retry or a verdict only once it left its earlier rest

State:
- Run progress is in memory; the lasting state is the session log and the inbox with its offset file

Facts:
- A `thread` agent whose engine cannot be reached does not start: the reason goes to the runner's log
- On Pi the task's rounds are driven by the factory plugin inside Pi, so a message that leaves no `factory-state` entry means the plugin is not installed and the run is refused
- On the engine this process drives the rounds itself through the thread task flow, and the Pi event handling below that branch does not run
- Work in a checkout off the task's branch or in a rebase or merge is not committed here; the next lease of the slot keeps it under a ref
- Inbox lines wait while the task is `merging`, because the plugin would drop them
- A line that arrives after the run closed is the sender's to deliver with a new runner
- A merged or cancelled wave is not woken: its cancel would otherwise start a new wave runner after stopping the old one
- On Pi interactive dialogs of the agent are always answered as cancelled; the thread branch answers none
- Changed contracts of the task are appended to its next message, or on Pi sent as a follow-up of their own when a coder run begins; a failed check is only logged
- On Pi the session log is read for the task's state only on the signal, a written inbox, Pi's answer or a turn's or run's start or end, never on streamed content; a read every 2 s covers a missed cue

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runTaskCommand`](#interface-runTaskCommand) | function | ×0 | ×0 | Runs the message to the task's rest in a pi-slot, sending the lines of `inboxPath` meanwhile, and resolves with the… | `packages/agent-factory/src/task/runner.ts:95-392` |
| [`taskLaunch`](#interface-taskLaunch) | function | ×0 | ×0 | The task's settings and agents: the `/factory start` payload's in `message`, else the recorded `factory-task` entry's;… | `packages/agent-factory/src/task/runner.ts:73-77` |

<a id="interface-runTaskCommand"></a>

**`runTaskCommand`** · `packages/agent-factory/src/task/runner.ts:95-392` · function · ×0 files · ×0 uses

```ts
export async function runTaskCommand(taskId: string, sessionDir: string, sessionId: string, inboxPath: string, role: TaskRole, command: string): Promise<number>
```

Runs the message to the task's rest in a pi-slot, sending the lines of `inboxPath` meanwhile, and resolves with the
runner's exit code. The slot is freed only once the task's work is committed on its branch.

<a id="interface-taskLaunch"></a>

**`taskLaunch`** · `packages/agent-factory/src/task/runner.ts:73-77` · function · ×0 files · ×0 uses

```ts
export async function taskLaunch(sessionDir: string, sessionId: string, message: string): Promise<TaskLaunch | undefined>
```

The task's settings and agents: the `/factory start` payload's in `message`, else the recorded `factory-task` entry's; undefined before either.
