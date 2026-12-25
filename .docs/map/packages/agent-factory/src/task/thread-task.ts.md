# `packages/agent-factory/src/task/thread-task.ts`

Runs a task's coder or documenter as an agent thread on the engine and drives its rounds to the merge.

A coder can run as a harness-bridge thread instead of in a Pi session, where the factory's Pi extension would drive the task. The task runner then drives the task flow from here through the thread's hooks: before a tool call, on token usage and at each run's end. Rounds, merges and message rules are the same shared operations the Pi coder uses.

Consumes:
- The harness-bridge engine and its run hooks
- The coder role file and the place files (settings laid around a role, global and per repository) for a thread's first start
- The runner's inbox, and the outbox the coder's tools write notes and questions to
- The task's change signal, the inbox file's stamp and whether a run is active, as the cue to read the session log for the task's state

Provides:
- A task run that returns once the task rests, its command was refused or the runner is stopped, with the inbox's messages sent meanwhile
- The same `factory-*` entries in the session file that a Pi coder leaves, but for the request to report after much output (`factory-output-report`), which a thread is not sent, and with each message taken as a `factory-message` entry, which on Pi is a user message of the session
- The Pi-shaped events of each ended run for the runner, with its usage when the run completed and reported one
- The task's change signal after every `factory-*` entry (a `custom` one) it logs; a message to the coder in the log gives none

Invariants:
- Only this process writes the task log, and synchronously, so an entry is on disk before any reader is told of it
- A session keeps one thread for all its runs; a new one starts only when the engine no longer has the old one
- The outbox is drained before a round's steps, so a coder's question makes the task wait instead of ending the round
- The inbox offset is stored before its lines are sent, so no line goes out twice
- Only texts that came in as messages are logged as `factory-message`: in the thread the factory's own deliveries are user items too, so the transcript cannot tell them apart
- Each pass takes the cue before it reads the state and reads the inbox after it: otherwise a change is missed until the next slow read, or a line sent before the task rested stays unsent

State:
- The session file holds the factory's entries, never the thread's transcript
- Outgoing texts, the open commit message ask and the count of rate-limit reruns are in memory only and end with the runner

Facts:
- A shell command's writes cannot be named, so the guard lets them pass; the round's check of the main checkout catches misplaced work only when the worktree has no change
- After the output limit stops a run, the coder gets one more run for its handoff, and that run's end blocks the round
- The commit message is asked outside the conversation so later rounds do not pay for it; it becomes a turn of the thread when that gives no answer or a message is waiting
- A run end carries the round on before its steps after a rate limit, at most five times in a row with a growing wait, or when a sync of the worktree must be read by the coder
- A failing run end ends a task still `running` as `blocked`, because a task left `running` would keep the runner waiting
- The exit code is 0 even when the command was refused: the refusal is only logged
- A task found in a state that does not rest was interrupted, since a run is active only inside the runner that started it
- `coder.role.md` is loaded for a documenter too; the factory's system parts that the role file lacks go into the briefing
- Model, thinking level and places are set at the thread's start only; later messages do not resolve places again
- A message that arrives at a run's end becomes that run's continuation, unless the coder asked a question in that run: then it stays in memory. One during a run is steered into it
- A message still waiting when a round's steps would rest or merge the task opens a message round instead, unless the round was cancelled
- A read of the state every 2 s covers a missed cue

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](../agents/prompts.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central/central.ts`](../central/central.ts.md)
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
| [`CHECK_INTERVAL_MS`](#interface-CHECK_INTERVAL_MS) | constant | ×1 | ×1 | How often a runner reads the task's state without any news: the safety net for a missed signal. | `packages/agent-factory/src/task/thread-task.ts:89` |
| [`LEAVES_REST`](#interface-LEAVES_REST) | constant | ×1 | ×1 | The commands that start from a resting state and must leave it before the runner may end. | `packages/agent-factory/src/task/thread-task.ts:84` |
| [`NEWS_POLL_MS`](#interface-NEWS_POLL_MS) | constant | ×1 | ×1 | How often a runner looks for the task's signal and new inbox lines, which costs no read of the session log. | `packages/agent-factory/src/task/thread-task.ts:87` |
| [`runThreadTask`](#interface-runThreadTask) | function | ×1 | ×1 | Runs `command` (a `/factory` verb or a message for the coder) on the task's thread until the task rests after it left… | `packages/agent-factory/src/task/thread-task.ts:130-173` |
| [`taskNewsStamp`](#interface-taskNewsStamp) | function | ×1 | ×1 | Differs from an earlier look once the task was signalled (`signalTaskChanged`) or its inbox written since. | `packages/agent-factory/src/task/thread-task.ts:122-124` |
| [`ThreadTaskInput`](#interface-ThreadTaskInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/thread-task.ts:95-119` |

<a id="interface-CHECK_INTERVAL_MS"></a>

**`CHECK_INTERVAL_MS`** · `packages/agent-factory/src/task/thread-task.ts:89` · constant · ×1 files · ×1 uses

```ts
export const CHECK_INTERVAL_MS
```

How often a runner reads the task's state without any news: the safety net for a missed signal.

<a id="interface-LEAVES_REST"></a>

**`LEAVES_REST`** · `packages/agent-factory/src/task/thread-task.ts:84` · constant · ×1 files · ×1 uses

```ts
export const LEAVES_REST
```

The commands that start from a resting state and must leave it before the runner may end.

<a id="interface-NEWS_POLL_MS"></a>

**`NEWS_POLL_MS`** · `packages/agent-factory/src/task/thread-task.ts:87` · constant · ×1 files · ×1 uses

```ts
export const NEWS_POLL_MS
```

How often a runner looks for the task's signal and new inbox lines, which costs no read of the session log.

<a id="interface-runThreadTask"></a>

**`runThreadTask`** · `packages/agent-factory/src/task/thread-task.ts:130-173` · function · ×1 files · ×1 uses

```ts
export async function runThreadTask(input: ThreadTaskInput, command: string): Promise<number>
```

Runs `command` (a `/factory` verb or a message for the coder) on the task's thread until the task rests after it
left its rest, sending the inbox's lines meanwhile; resolves with the runner's exit code.

<a id="interface-taskNewsStamp"></a>

**`taskNewsStamp`** · `packages/agent-factory/src/task/thread-task.ts:122-124` · function · ×1 files · ×1 uses

```ts
export function taskNewsStamp(taskId: string, inboxPath: string): string
```

Differs from an earlier look once the task was signalled (`signalTaskChanged`) or its inbox written since.

<a id="interface-ThreadTaskInput"></a>

**`ThreadTaskInput`** · `packages/agent-factory/src/task/thread-task.ts:95-119` · interface · ×0 files · ×0 uses

```ts
export interface ThreadTaskInput
```
