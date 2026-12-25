# `packages/agent-factory/src/task/thread-task.ts`

Runs a task's coder or documenter as an agent thread on the engine and drives its rounds to the merge.

A coder can run as a harness-bridge thread instead of in a Pi session, where the factory's Pi extension would drive the task. The task runner then drives the task flow from here through the thread's hooks: before a tool call, between two steps and at each run's end. Rounds, merges, output limits and message rules are the same shared operations the Pi coder uses.

Consumes:
- The harness-bridge engine and its run hooks
- The coder role file and the thread definition of `agents/thread-agent.ts` for a thread's first start
- The thread follower, transcript entries and model requests of `agents/thread-transcript.ts`
- The runner's inbox, and the outbox the coder's tools write notes and questions to
- The runner's measurement of the thread's process, followed before a run is sent and read at each run end
- A writer of wave notes handed in by the runner, because the wave area lies above this one

Provides:
- A task run that returns once the task rests, its command was refused or the runner is stopped, with the inbox's messages sent meanwhile
- The same `factory-*` entries in the session file that a Pi coder leaves, each message taken as a `factory-message` entry
- Between steps: the sync of the worktree and the output limit's report and stop; an accepted question ends the turn
- The Pi-shaped events of the coder's runs for the runner, each once, while they go on
- A message refused because the wave's task is done is handed to the wave as a note

Invariants:
- Only this process writes the task log, and synchronously, so an entry is on disk before any reader is told of it
- Every text the factory gives the coder is logged as `custom_message` before the thread takes it, with exactly that content
- A session keeps one thread for all its runs; a new one starts only when the engine no longer has the old one
- A turn a lost runner left running is interrupted before the hooks are attached, so none of its work counts
- A step that ends the turn, a failed one included, takes the pending messages back: the engine would start a turn no run end of the task's expects
- A cancelled or interrupted run sends nothing more
- Nothing decided at a step rests on that step's events, which arrive later; the step itself is what is used
- The inbox offset is stored before its lines are sent, so no line goes out twice
- The thread's system prompt is the factory's composed one, the repository's coder prompt and the worktree section; its first message holds the task alone

State:
- The session file holds the factory's entries, never the thread's transcript
- Outgoing texts, the open commit message ask, the output-count entries of the active run and the count of rate-limit reruns are in memory only

Facts:
- The step hook only peeks at the outbox; a question and the notes are recorded at the run end
- Messages taken back at a stopped turn, or arriving while it ends, are sent by its run end, which first routes them to the task it rested (an answer after a question, a new round after the output stop), unless the run was cancelled or interrupted
- The cancel is read before the task is settled, since settling forgets it
- Taking back skips a message the running turn took meanwhile (`not_found` or `conflict`)
- A thread created without `afterStep` (earlier release) rejects it on attach with `invalid_input`: the hooks are then attached without it and the limits act at run ends only
- A step after the output stop means the coder called a tool instead of writing its handoff: the turn ends there
- A failing step or run end blocks a running task, since a throwing `afterStep` would otherwise count as continue
- An ask is refused when its message holds other calls or a message is pending, read from the thread's model requests
- A shell command's writes cannot be named, so the guard lets them pass
- The commit message is asked outside the conversation so later rounds do not pay for it
- A run end carries the round on before its steps after a rate limit, at most five times in a row with a growing wait, or when the coder must read something
- The exit code is 0 even when the command was refused: the refusal is only logged
- A task found in a state that does not rest was interrupted, since a run is active only inside the runner that started it
- Model, thinking level and definition are set at the thread's start only
- A read of the state every 2 s covers a missed cue

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](../agents/prompts.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](../agents/thread-agent.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central/central.ts`](../central/central.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](output-limits.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](tool-outbox.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](worktree-sync.ts.md)

## Imported by

- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHECK_INTERVAL_MS`](#interface-CHECK_INTERVAL_MS) | constant | ×1 | ×1 | How often a runner reads the task's state without any news: the safety net for a missed signal. | `packages/agent-factory/src/task/thread-task.ts:101` |
| [`LEAVES_REST`](#interface-LEAVES_REST) | constant | ×1 | ×1 | The commands that start from a resting state and must leave it before the runner may end. | `packages/agent-factory/src/task/thread-task.ts:96` |
| [`NEWS_POLL_MS`](#interface-NEWS_POLL_MS) | constant | ×1 | ×1 | How often a runner looks for the task's signal and new inbox lines, which costs no read of the session log. | `packages/agent-factory/src/task/thread-task.ts:99` |
| [`runThreadTask`](#interface-runThreadTask) | function | ×1 | ×1 | Runs `command` (a `/factory` verb or a message for the coder) on the task's thread until the task rests after it left… | `packages/agent-factory/src/task/thread-task.ts:148-192` |
| [`taskNewsStamp`](#interface-taskNewsStamp) | function | ×1 | ×1 | Differs from an earlier look once the task was signalled (`signalTaskChanged`) or its inbox written since. | `packages/agent-factory/src/task/thread-task.ts:140-142` |
| [`ThreadTaskInput`](#interface-ThreadTaskInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/thread-task.ts:110-137` |

<a id="interface-CHECK_INTERVAL_MS"></a>

**`CHECK_INTERVAL_MS`** · `packages/agent-factory/src/task/thread-task.ts:101` · constant · ×1 files · ×1 uses

```ts
export const CHECK_INTERVAL_MS
```

How often a runner reads the task's state without any news: the safety net for a missed signal.

<a id="interface-LEAVES_REST"></a>

**`LEAVES_REST`** · `packages/agent-factory/src/task/thread-task.ts:96` · constant · ×1 files · ×1 uses

```ts
export const LEAVES_REST
```

The commands that start from a resting state and must leave it before the runner may end.

<a id="interface-NEWS_POLL_MS"></a>

**`NEWS_POLL_MS`** · `packages/agent-factory/src/task/thread-task.ts:99` · constant · ×1 files · ×1 uses

```ts
export const NEWS_POLL_MS
```

How often a runner looks for the task's signal and new inbox lines, which costs no read of the session log.

<a id="interface-runThreadTask"></a>

**`runThreadTask`** · `packages/agent-factory/src/task/thread-task.ts:148-192` · function · ×1 files · ×1 uses

```ts
export async function runThreadTask(input: ThreadTaskInput, command: string): Promise<number>
```

Runs `command` (a `/factory` verb or a message for the coder) on the task's thread until the task rests after it
left its rest, sending the inbox's lines meanwhile; resolves with the runner's exit code.

<a id="interface-taskNewsStamp"></a>

**`taskNewsStamp`** · `packages/agent-factory/src/task/thread-task.ts:140-142` · function · ×1 files · ×1 uses

```ts
export function taskNewsStamp(taskId: string, inboxPath: string): string
```

Differs from an earlier look once the task was signalled (`signalTaskChanged`) or its inbox written since.

<a id="interface-ThreadTaskInput"></a>

**`ThreadTaskInput`** · `packages/agent-factory/src/task/thread-task.ts:110-137` · interface · ×0 files · ×0 uses

```ts
export interface ThreadTaskInput
```
