# `packages/agent-factory/src/task/thread-task.ts`

Runs a task's coder or documenter as an agent thread on the engine and drives its rounds to the merge.

A coder is a harness-bridge thread; the task runner drives the task flow from here through the thread's hooks: before a tool call, between two steps and at each run's end. Rounds, merges, output limits and message rules are the operations of `ops.ts`, which the factory's Pi extension shares.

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
- A block reason starting `engine: ` for a task that lost the engine, and the test the wave uses to find such tasks
- The coder's scratch folder, which git ignores, in the leased slot before any run

Invariants:
- Only this process writes the task log, and synchronously, so an entry is on disk before any reader is told of it
- Every text the factory gives the coder is logged as `custom_message` before the thread takes it, with exactly that content
- A session keeps one thread for all its runs; a new one starts only when the engine no longer has the old one
- A turn a lost runner left running is interrupted before the hooks are attached, so none of its work counts
- A step that ends the turn, a failed one included, takes the pending messages back: the engine would start a turn no run end of the task's expects
- A cancelled or interrupted run sends nothing more
- Nothing decided at a step rests on that step's events, which arrive later; the step itself is what is used
- The inbox offset is stored before its lines are sent, so no line goes out twice
- The thread's system prompt is the factory's composed one, the repository's coder prompt and the worktree section; its first message holds the task alone, preceded by the task restated (`coderFirstMessage`) when the task ran before and has no thread

State:
- The session file holds the factory's entries, never the thread's transcript
- Outgoing texts, the open commit message ask, the output-count entries of the active run and the count of rate-limit reruns are in memory only

Facts:
- The write guard judges the call's own input through `worktreeRefusal`, as the Pi session does, not the paths the harness names in `writes`, which lack `hashline_edit`
- After an output stop `grep`, `find` and `ls` still run until the step ends the turn: the hook gates only `read`, the ask and tools that are not read-only built-ins
- Dialogs an extension opens in the thread are cancelled by the thread follower, not here
- Engine loss is an `EngineError` `unavailable`, or a failed run with the engine's `TURN_LEFT_WITHOUT_END` message, which a crash of the thread's own Pi process gives too; other failed runs stay `agent_error`
- A service that stays out of reach reports no run end: `onFollowLost` then rests a running task, `cancelled` if it was being cancelled; without it the runner would wait forever
- The step hook only peeks at the outbox; a question and the notes are recorded at the run end
- Messages taken back at a stopped turn, or arriving while it ends, are sent by its run end, which first routes them to the task it rested (an answer after a question, a new round after the output stop), unless the run was cancelled or interrupted
- The cancel is read before the task is settled, since settling forgets it
- Taking back skips a message the running turn took meanwhile (`not_found` or `conflict`)
- A thread created without `afterStep` (earlier release) rejects it on attach with `invalid_input`: the hooks are then attached without it and the limits act at run ends only
- A step after the output stop means the coder called a tool instead of writing its handoff: the turn ends there
- A failing step or run end blocks a running task, since a throwing `afterStep` would otherwise count as continue
- An ask is refused when its message holds other calls or a message is pending, read from the thread's model requests
- A shell command's writes are not judged by the guard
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
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](../agents/thread-agent.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](../agents/thread-launch.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/pi-events.ts`](../base/pi-events.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](output-limits.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](tool-outbox.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](worktree-sync.ts.md)

## Imported by

- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isEngineBlock`](#interface-isEngineBlock) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/thread-task.ts:113-115` |
| [`ENGINE_REASON_PREFIX`](#interface-ENGINE_REASON_PREFIX) | constant | ×1 | ×1 | Starts the reason of a task blocked because it lost the engine. | `packages/agent-factory/src/task/thread-task.ts:111` |
| [`runThreadTask`](#interface-runThreadTask) | function | ×1 | ×1 | Runs `command` (a `/factory` verb or a message for the coder) on the task's thread until the task rests after it left… | `packages/agent-factory/src/task/thread-task.ts:171-217` |
| [`ThreadTaskInput`](#interface-ThreadTaskInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/thread-task.ts:133-160` |

<a id="interface-isEngineBlock"></a>

**`isEngineBlock`** · `packages/agent-factory/src/task/thread-task.ts:113-115` · function · ×2 files · ×2 uses

```ts
export function isEngineBlock(task: { state: State | null; reason: string | null; running: boolean }): boolean
```

<a id="interface-ENGINE_REASON_PREFIX"></a>

**`ENGINE_REASON_PREFIX`** · `packages/agent-factory/src/task/thread-task.ts:111` · constant · ×1 files · ×1 uses

```ts
export const ENGINE_REASON_PREFIX
```

Starts the reason of a task blocked because it lost the engine.

<a id="interface-runThreadTask"></a>

**`runThreadTask`** · `packages/agent-factory/src/task/thread-task.ts:171-217` · function · ×1 files · ×1 uses

```ts
export async function runThreadTask(input: ThreadTaskInput, command: string): Promise<number>
```

Runs `command` (a `/factory` verb or a message for the coder) on the task's thread until the task rests after it
left its rest, sending the inbox's lines meanwhile; resolves with the runner's exit code.

<a id="interface-ThreadTaskInput"></a>

**`ThreadTaskInput`** · `packages/agent-factory/src/task/thread-task.ts:133-160` · interface · ×0 files · ×0 uses

```ts
export interface ThreadTaskInput
```
