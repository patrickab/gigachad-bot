# `packages/agent-factory/src/pi/task-session.ts`

Runs a factory task inside its coder's Pi session: messages, coder tools, checks after each turn and the merge

A coder agent works on a task in its own Pi session, and the factory must act around it: decide what an incoming message does, check and review the work when the coder stops, and merge it. This module connects Pi's events to those steps, whose logic it shares with coders that run as threads. It also keeps the coder inside its worktree and its work up to date with the branch it merges into.

Consumes:
- The task's state, rebuilt from the entries of the session branch
- The task operations shared with thread coders: message routes, round end, resume and merge
- `factory.yaml` and the role prompts at the task's base commit, never from the tree the coder edits; the finding categories alone come from the default branch's tip
- The task's record, and from the wave area what the task takes from its wave, which can forbid the merge
- The coder's message pool through `task/coder-inbox.ts`, shared with thread coders, and the task's change signal, which tells of a waiting message
- The hand-over course of `task/coder-hand-over.ts`, shared with thread coders
- The task's lock, which it shares with the task's runner and the factory's actions

Provides:
- The hooks the extension runs while the session holds a task
- The coder's tools: reporting a finding, `factory_message` to its partner, the map, and `coder_done` and `commit_message`, registered here because this Pi has no factory tool server
- The task's change signal after every `factory-*` entry, once it can be read in the session file
- A message refused because the wave's task is done is kept as a note of the wave to the supervisor, also one typed into the session
- A round that pauses on the coder's open question without a default and resumes on its answer, from the pool or typed

Invariants:
- The target branch is merged into the worktree only when no tool runs
- `write`, `edit` and `hashline_edit` are refused a path outside the worktree; the shell and other tools are not guarded, and the round's check of the main checkout looks for their changes only when the worktree has none
- After an output stop every tool call but `coder_done` is refused and the round ends blocked without its checks
- A run of a task with a record starts only while this Pi holds the task's lock, kept through running, merging and waiting for an answer; any other rest and the session's end release it. A Pi with an assignment leaves the lock to its runner
- The pool is used only while the task is held; its messages enter the session as entries at a step's or run's end, never through Pi's queue

State:
- In memory per session: the task's snapshot, the pending message route, the open commit message ask, the hand-over turn last opened, how the last round ended, the held lock with the pool's inbox and the messages not yet given; the session branch is the durable copy of the snapshot, the others are lost with the process

Facts:
- Pi validates a hand-over call by its schema before it runs the tool, so such a refusal is counted against the turn's refusal limit at the step's end
- A run that ends without its required hand-over is asked for it once before the round's steps, unless a message waits or files changed since the commit message was asked for
- An error right after an accepted hand-over does not end the round as `agent_error`
- A commit message ask an aborted run left open is dropped as a new round starts
- An accepted `coder_done` a dead process did not log is logged once the task is held
- The merge starts when the run has settled and is not awaited there: Pi holds back every prompt, a cancel included, until that handler returns
- Pi ends a run early only when every call of an answer says so: after an ask beside other calls the next step's calls are refused while the question is open, and the run's end records the pause
- The finding categories are resolved before `/factory start` runs, since the start's message begins the first turn; categories that cannot be read therefore fail the start
- A session that already holds a task never fails on unreadable categories: it warns and gets a factory agent's default categories, so its tools are registered and an interrupted task is still recognised
- The system prompt names the session folder unresolved, never its slot: a slot path would make a resume in another slot rewrite the session file
- A task found in a state that does not rest at session start was interrupted if the lock is free: it ends blocked, or merged when its merge had landed. With the lock held elsewhere nothing is written
- The model is not set again when it is already current: the switch event could make an extension persist it into the worktree
- The coder's turn end waits for its scouts' reports, which carry the run on, except after an error, an abort or an output stop and while a commit message is asked for
- Pi writes the entries a turn's end returns only after that handler, so their signal waits for the next `agent_start` or `agent_settled`
- The task's record is read by the id in the Pi's assignment; only a user's own Pi, which has none, finds it by its session
- When the session file holds more task states than this session read, another process worked the task: the lock is given back and the user is told to open the session again
- Pi may refuse a message after its `input` handlers ran, without telling them; a run missing for 30 s gives the lock back, and a round that had resumed ends blocked
- A task without a record has no lock and no pool: its ask still pauses it, and the next typed message answers it
- A changed contract is told at a run's start and when a run's end goes on, not at each step
- Message pools out of reach at a run's end block the task as a lost engine does

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/actions/spawn-subagent-tool.ts`](../actions/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](../agents/thread-launch.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/models.ts`](../base/models.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/pi/pool-tool.ts`](pool-tool.ts.md)
- [`packages/agent-factory/src/pi/session-messages.ts`](session-messages.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](../task/coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](../task/coder-inbox.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](../task/pipeline.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](../wave/coder-seat.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskSession`](#interface-TaskSession) | interface | ×1 | ×3 | The task session's part of the extension: `pi/index.ts` runs its hooks while the session is a task's. | `packages/agent-factory/src/pi/task-session.ts:173-190` |
| [`createTaskSession`](#interface-createTaskSession) | function | ×0 | ×0 | The task session of `pi`; `onTask` is told each time `/factory start` leaves the session holding a task. | `packages/agent-factory/src/pi/task-session.ts:193-828` |
| [`sessionWave`](#interface-sessionWave) | function | ×0 | ×0 | `taskRunWave` of the task in this Pi's session `sessionId`. | `packages/agent-factory/src/pi/task-session.ts:154-157` |

<a id="interface-TaskSession"></a>

**`TaskSession`** · `packages/agent-factory/src/pi/task-session.ts:173-190` · interface · ×1 files · ×3 uses

```ts
export interface TaskSession
```

The task session's part of the extension: `pi/index.ts` runs its hooks while the session is a task's.

<a id="interface-createTaskSession"></a>

**`createTaskSession`** · `packages/agent-factory/src/pi/task-session.ts:193-828` · function · ×0 files · ×0 uses

```ts
export function createTaskSession(pi: ExtensionAPI, onTask: () => void): TaskSession
```

The task session of `pi`; `onTask` is told each time `/factory start` leaves the session holding a task.

<a id="interface-sessionWave"></a>

**`sessionWave`** · `packages/agent-factory/src/pi/task-session.ts:154-157` · function · ×0 files · ×0 uses

```ts
export async function sessionWave(sessionId: string): ReturnType<typeof taskRunWave>
```

`taskRunWave` of the task in this Pi's session `sessionId`.
