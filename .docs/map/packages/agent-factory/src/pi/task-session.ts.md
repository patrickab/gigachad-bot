# `packages/agent-factory/src/pi/task-session.ts`

Runs a factory task inside its coder's Pi session: messages, coder tools, checks after each turn and the merge

A coder agent works on a task in its own Pi session, and the factory must act around it: decide what an incoming message does, check and review the work when the coder stops, and merge it. This module connects Pi's events to those steps, whose logic it shares with coders that run as threads. It also keeps the coder inside its worktree and its work up to date with the branch it merges into.

Consumes:
- The task's state, rebuilt from the entries of the session branch
- The task operations shared with thread coders: message routes, round end, resume and merge
- `factory.yaml` and the role prompts at the task's base commit, never from the tree the coder edits
- The task's record, and from the wave area what the task takes from its wave, which can forbid the merge
- The declarations of the ask and note tools shared with thread coders, to which this host adds that an ask terminates the run

Provides:
- The hooks the extension runs while the session holds a task
- The coder's tools: feedback, asking the supervisor, notes and the map
- The task's change signal after every `factory-*` entry, once it can be read in the session file
- A message refused because the wave's task is done is kept as a note of the wave to the supervisor, also one typed into the session

Invariants:
- The target branch is merged into the worktree only when no tool runs
- `write`, `edit` and `hashline_edit` are refused a path outside the worktree; the shell and other tools are not guarded, and the round's check of the main checkout looks for their changes only when the worktree has none
- After an output stop every tool call is refused and the round ends blocked without its checks

State:
- In memory per session: the task's snapshot, the pending message route, the open commit message ask and how the last round ended; the session branch is the durable copy of the snapshot, the others are lost with the process

Facts:
- The merge starts when the run has settled and is not awaited there: Pi holds back every prompt, a cancel included, until that handler returns
- A question to the supervisor is refused beside other tool calls or with a message queued, because Pi would then not end the turn
- The system prompt names the session folder unresolved, never its slot: a slot path would make a resume in another slot rewrite the session file
- A task found in a state that does not rest at session start was interrupted: it ends blocked, unless its merge had already landed, which is then recorded
- The model is not set again when it is already current: the switch event could make an extension persist it into the worktree
- The coder's turn end waits for its scouts' reports, which carry the run on, except after an error, an abort or an output stop and while a commit message is asked for
- Pi writes the entries a turn's end returns only after that handler, so their signal waits for the next `agent_start` or `agent_settled`
- The task's record is read by the id in the Pi's assignment; only a user's own Pi, which has none, finds it by its session

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/agent-values.ts`](../actions/agent-values.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/actions/scout-tool.ts`](../actions/scout-tool.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/feedback-tool.ts`](feedback-tool.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/task/coder-tools.ts`](../task/coder-tools.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](../task/tool-outbox.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createTaskSession`](#interface-createTaskSession) | function | ×1 | ×1 | The task session of `pi`; `onTask` is told each time `/factory start` leaves the session holding a task. | `packages/agent-factory/src/pi/task-session.ts:157-444` |
| [`TaskSession`](#interface-TaskSession) | interface | ×0 | ×0 | The task session's part of the extension: `pi/index.ts` runs its hooks while the session is a task's. | `packages/agent-factory/src/pi/task-session.ts:137-154` |
| [`sessionWave`](#interface-sessionWave) | function | ×0 | ×0 | `taskRunWave` of the task in this Pi's session `sessionId`. | `packages/agent-factory/src/pi/task-session.ts:110-113` |

<a id="interface-createTaskSession"></a>

**`createTaskSession`** · `packages/agent-factory/src/pi/task-session.ts:157-444` · function · ×1 files · ×1 uses

```ts
export function createTaskSession(pi: ExtensionAPI, onTask: () => void): TaskSession
```

The task session of `pi`; `onTask` is told each time `/factory start` leaves the session holding a task.

<a id="interface-TaskSession"></a>

**`TaskSession`** · `packages/agent-factory/src/pi/task-session.ts:137-154` · interface · ×0 files · ×0 uses

```ts
export interface TaskSession
```

The task session's part of the extension: `pi/index.ts` runs its hooks while the session is a task's.

<a id="interface-sessionWave"></a>

**`sessionWave`** · `packages/agent-factory/src/pi/task-session.ts:110-113` · function · ×0 files · ×0 uses

```ts
export async function sessionWave(sessionId: string): ReturnType<typeof taskRunWave>
```

`taskRunWave` of the task in this Pi's session `sessionId`.
