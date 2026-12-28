# `packages/agent-factory/src/task/thread-task.ts`

Runs a task's coder or documenter as an agent thread on the engine and drives its rounds to the merge.

A coder is a harness-bridge thread; the task runner drives the task flow from here through the thread's hooks: before a tool call, between two steps and at each run's end. Rounds, merges, output limits and message rules are the operations of `ops.ts`, which the factory's Pi extension shares. A task no runner works is cancelled from here too, through the same log, without a slot or a new thread.

Consumes:
- The harness-bridge engine and its run hooks
- For a thread's first start, the role of the task's coder or documenter (`loadThreadRole`: its definition `agents/<role>.md` with the factory's server tools) and the thread definition of `agents/thread-agent.ts`
- The thread follower, transcript entries, model requests and the schema question outside the conversation of `agents/thread-transcript.ts`
- The coder's hand-overs (`coder_done`, `commit_message`) through `coder-hand-over.ts`
- The coder's message pool through `coder-inbox.ts`, the runner's inbox for the factory's own words, and the outbox of threads that still have the old tools
- The runner's measurement of the thread's process, followed before a run is sent and read at each run end
- A writer of wave notes handed in by the runner, because the wave area lies above this one
- The task's cancel request mark, which tells a stop for a cancel from any other stop

Provides:
- A task run that returns once the task rests and no waiting message takes it up, its command was refused or the runner is stopped
- A runner stopped for a requested cancel kills its round's or merge's commands and waits for what they record; any other stop only interrupts the run
- Cancel of a task no runner works: it ends `cancelled`, or merged when its merge had landed, and a turn a dead runner left on its thread is ended
- The same `factory-*` entries in the session file that a Pi coder leaves, accepted hand-overs included, each message taken as a `factory-message` entry
- Between steps: the sync of the worktree and the output limit's report and stop; an open question of the coder without a default ends the turn
- The Pi-shaped events of the coder's runs for the runner, each once, while they go on
- A message refused because the wave's task is done is handed to the wave as a note
- A block reason starting `engine: ` for a task that lost the engine or the message pools
- The coder's scratch folder, which git ignores, in the leased slot before any run
- A thread start on an engine service too old for it waits for a newer one: commands and messages are still taken meanwhile, and a cancel or stop ends the wait and rests the task as after an aborted run

Invariants:
- While a runner lives only it writes the task log; the cancel without a runner writes it under the task's lock. Both write synchronously, so an entry is on disk before any reader is told of it
- Every text the factory gives the coder's conversation is logged as `custom_message` before the thread takes it, with exactly that content
- A session keeps one thread for all its runs; a new one starts only when the engine no longer has the old one
- The turn that says which hand-over is expected is opened before the message it belongs to goes to the coder
- A turn a lost runner left running is interrupted before the hooks are attached, so none of its work counts
- A step that ends the turn, a failed one included, takes the pending messages back: the engine would start a turn no run end of the task's expects
- A cancelled or interrupted run sends nothing more
- A text steered while a start waited does not start the thread once that start was cancelled
- Nothing decided at a step rests on that step's events, which arrive later; the step itself is what is used
- The inbox offset is stored before a line is sent, so no line goes out twice; a line with a sender line moves it only after its post into the pool, whose derived id prevents a second one
- Whether a question pauses the task is asked of the pools at the step that called the pool tool and again at the run end, before the round's steps
- The thread's system prompt is the factory's composed one, the repository's coder prompt and the worktree section; its first message holds the task alone, preceded by the task restated (`coderFirstMessage`) when the task ran before and has no thread

State:
- The session file holds the factory's entries, never the thread's transcript
- Outgoing texts, the open commit message ask, the opened hand-over turn, the thread's hand-over tools, the output-count entries of the active run and the count of rate-limit reruns are in memory only

Facts:
- A command or fetched message returns once its texts are sent or the start waits for a newer engine service, else a cancel could not be read for hours
- An interrupt with no thread yet first awaits the send under way: the start ends as cancelled or leaves a run to interrupt
- The cancel without a runner waits at most 2 s for the engine to end a left turn: the task is cancelled either way
- The write guard judges the call's own input through `worktreeRefusal`, as the Pi session does, not the paths the harness names in `writes`, which lack `hashline_edit`
- After an output stop the hook refuses the calls it gates except `coder_done`; `grep`, `find` and `ls` are not gated and run until the step ends the turn
- Dialogs an extension opens in the thread are cancelled by the thread follower, not here
- A missing `coder_done` is asked for once, before the round's steps, unless the run failed, a message waits that gets a round of its own, or the tree changed since an open commit message ask
- An accepted `coder_done` is logged at each run end and as a runner starts, so one accepted just before a runner died is not lost
- A run that fails right after the accepted hand-over call counts as ended: all that was missing is the short reply
- A thread started without the hand-over tools reports in prose; its commit message is asked outside the conversation only, and a waiting message gets a round of its own
- Engine loss is an `EngineError` `unavailable`, message pools out of reach at a run end, or a failed run with the engine's `TURN_LEFT_WITHOUT_END` message, which a crash of the thread's own Pi process gives too; other failed runs stay `agent_error`
- A faulty agent definition met when the thread starts blocks the task as `agent_error`
- A service that stays out of reach reports no run end: `onFollowLost` then rests a running task, `cancelled` if it was being cancelled; without it the runner would wait forever
- The step hook only peeks at the outbox; its question and notes are posted at the run end
- An answer that is there when the turn ends continues the round at once, before its checks run
- The poll loop fetches the pool on the task's signal, before the runner leaves and every 30 s; it does not ask the pools at each poll
- `/factory messages` itself does nothing: the fetch that follows every accepted command takes the task up, or none does
- Messages taken back at a stopped turn, or arriving while it ends, are sent by its run end, which first routes them to the task it rested (a new round after the output stop), unless the run was cancelled or interrupted
- Behind a pausing question a pool message waits for the answer, as the pools keep it; a factory word (contract note, sync, notice) is kept nowhere else, so the coder gets it in one more run first, whose first step that calls tools, or its end, pauses the task if the question is still open
- Texts are joined when sent, so one taken back can hold a pool message and a factory word: anything that is not exactly one pool message counts as a factory word
- The cancel is read before the task is settled, since settling forgets it
- Taking back skips a message the running turn took meanwhile (`not_found` or `conflict`)
- A thread created without `afterStep` (earlier release) rejects it on attach with `invalid_input`: the hooks are then attached without it and the limits act at run ends only
- A step after the output stop ends the turn, unless it called `coder_done`, was refused and may call again
- A failing step or run end blocks a running task, since a throwing `afterStep` would otherwise count as continue
- An ask of the old tool is refused when its message holds other calls or a message is pending, read from the thread's model requests
- A shell command's writes are not judged by the guard
- The commit message is asked outside the conversation so later rounds do not pay for it; it becomes a turn of the thread with the `commit_message` tool only when that gives no accepted message or a message for the coder joins it, and then a message given already is dropped
- A run end carries the round on before its steps after a rate limit, at most five times in a row with a growing wait, or when the coder must read something
- The exit code is 0 even when the command was refused: the refusal is only logged
- A task found in a state that does not rest was interrupted, since a run is active only inside the runner that started it
- Model, thinking level and definition are set at the thread's start only
- A read of the state every 2 s covers a missed cue
- The run end fetches the pool again once the round's steps, or the commit message question, are through: a sender does not wait until its message was taken, and a wave's task that is done takes none any more

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/agents/rate-limit-wait.ts`](../agents/rate-limit-wait.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](../agents/thread-agent.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](../agents/thread-launch.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/pi-events.ts`](../base/pi-events.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](coder-inbox.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](output-limits.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](tool-outbox.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](worktree-sync.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FETCH_INTERVAL_MS`](#interface-FETCH_INTERVAL_MS) | constant | ×1 | ×2 | How often a runner fetches the coder's messages without any news: the safety net for a missed signal, and the retry of… | `packages/agent-factory/src/task/thread-task.ts:147` |
| [`NEWS_POLL_MS`](#interface-NEWS_POLL_MS) | constant | ×1 | ×1 | How often a runner looks for the task's signal and new inbox lines, which costs no read of the session log. | `packages/agent-factory/src/task/thread-task.ts:143` |
| [`ThreadTaskInput`](#interface-ThreadTaskInput) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/thread-task.ts:177-210` |
| [`engineReason`](#interface-engineReason) | constant | ×1 | ×1 | The reason of a task blocked because it lost the engine, or the message pools without which its coder cannot ask. | `packages/agent-factory/src/task/thread-task.ts:159` |
| [`runThreadTask`](#interface-runThreadTask) | function | ×1 | ×1 | Runs `argument` (a `/factory` verb or a message for the coder) on the task's thread until the task rests after it left… | `packages/agent-factory/src/task/thread-task.ts:221-302` |
| [`MESSAGES_COMMAND`](#interface-MESSAGES_COMMAND) | constant | ×0 | ×0 | Asks a runner to do what the coder's waiting messages ask for, which it does after every command. | `packages/agent-factory/src/task/thread-task.ts:166` |
| [`cancelWithoutRunner`](#interface-cancelWithoutRunner) | function | ×0 | ×0 | Ends the task `cancelled` in its log, or `done` when its merge landed (`cancelLeftTask`), then the turn a dead runner… | `packages/agent-factory/src/task/thread-task.ts:1012-1030` |

<a id="interface-FETCH_INTERVAL_MS"></a>

**`FETCH_INTERVAL_MS`** · `packages/agent-factory/src/task/thread-task.ts:147` · constant · ×1 files · ×2 uses

```ts
export const FETCH_INTERVAL_MS
```

How often a runner fetches the coder's messages without any news: the safety net for a missed signal, and the retry of a failed fetch.

<a id="interface-NEWS_POLL_MS"></a>

**`NEWS_POLL_MS`** · `packages/agent-factory/src/task/thread-task.ts:143` · constant · ×1 files · ×1 uses

```ts
export const NEWS_POLL_MS
```

How often a runner looks for the task's signal and new inbox lines, which costs no read of the session log.

<a id="interface-ThreadTaskInput"></a>

**`ThreadTaskInput`** · `packages/agent-factory/src/task/thread-task.ts:177-210` · interface · ×1 files · ×2 uses

```ts
export interface ThreadTaskInput
```

<a id="interface-engineReason"></a>

**`engineReason`** · `packages/agent-factory/src/task/thread-task.ts:159` · constant · ×1 files · ×1 uses

```ts
export const engineReason
```

The reason of a task blocked because it lost the engine, or the message pools without which its coder cannot ask.

<a id="interface-runThreadTask"></a>

**`runThreadTask`** · `packages/agent-factory/src/task/thread-task.ts:221-302` · function · ×1 files · ×1 uses

```ts
export async function runThreadTask(input: ThreadTaskInput, argument: string): Promise<number>
```

Runs `argument` (a `/factory` verb or a message for the coder) on the task's thread until the task rests after it
left its rest, giving the coder's messages and the inbox's lines meanwhile; resolves with the runner's exit code.

<a id="interface-MESSAGES_COMMAND"></a>

**`MESSAGES_COMMAND`** · `packages/agent-factory/src/task/thread-task.ts:166` · constant · ×0 files · ×0 uses

```ts
export const MESSAGES_COMMAND
```

Asks a runner to do what the coder's waiting messages ask for, which it does after every command.

<a id="interface-cancelWithoutRunner"></a>

**`cancelWithoutRunner`** · `packages/agent-factory/src/task/thread-task.ts:1012-1030` · function · ×0 files · ×0 uses

```ts
export async function cancelWithoutRunner(taskRecord: TaskRecord): Promise<void>
```

Ends the task `cancelled` in its log, or `done` when its merge landed (`cancelLeftTask`), then the turn a dead runner left
on its thread. The caller holds the task's lock and no runner of it lives.
