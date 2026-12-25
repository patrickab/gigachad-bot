# `packages/agent-factory/src/pi/task-session.ts`

Runs a factory task inside its coder's Pi session: messages, coder tools, checks after each turn and the merge

A coder agent works on a task in its own Pi session, and the factory must act around it: decide what an incoming message does, check and review the work when the coder stops, and merge it. This module connects Pi's events to those steps, whose logic it shares with coders that run as threads. It also keeps the coder inside its worktree and its work up to date with the branch it merges into.

Consumes:
- The task's state, rebuilt from the entries of the session branch
- The task operations shared with thread coders: message routes, round end, resume and merge
- `factory.yaml` and the role prompts at the task's base commit, never from the tree the coder edits
- The task's record and its wave, which can forbid the merge

Provides:
- The hooks the extension runs while the session holds a task
- The coder's tools: feedback, asking the supervisor, notes and the map
- The wave of a task session with the reason its merge must not land, and the retitling of a task, both used by the task runner too

Invariants:
- Once a wave's review began, none of its tasks merges until the wave builds or is orchestrated again: the reviewed tree is what lands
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

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/decision-ask.ts`](../base/decision-ask.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/feedback-tool.ts`](feedback-tool.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](../task/tool-outbox.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ASK_PARAMS`](#interface-ASK_PARAMS) | constant | ×1 | ×2 | The coder's `factory_ask_supervisor` parameters, shared with its thread tool (`agent-tools.ts`). | `packages/agent-factory/src/pi/task-session.ts:106-109` |
| [`NOTE_PARAMS`](#interface-NOTE_PARAMS) | constant | ×1 | ×2 | The coder's `factory_note` parameters, shared with its thread tool (`agent-tools.ts`). | `packages/agent-factory/src/pi/task-session.ts:112-117` |
| [`createTaskSession`](#interface-createTaskSession) | function | ×1 | ×1 | The task session of `pi`; `onTask` is told each time `/factory start` leaves the session holding a task. | `packages/agent-factory/src/pi/task-session.ts:205-484` |
| [`retitleSessionTask`](#interface-retitleSessionTask) | function | ×1 | ×1 | Sets the title of the task in the Pi session `sessionId`: its record and, for a wave's task, the wave's `update` event. | `packages/agent-factory/src/pi/task-session.ts:148-161` |
| [`sessionWave`](#interface-sessionWave) | function | ×1 | ×1 | The wave of the task in the Pi session `sessionId` (null: none) and why the task's merge must not land now… | `packages/agent-factory/src/pi/task-session.ts:128-145` |
| [`TaskSession`](#interface-TaskSession) | interface | ×0 | ×0 | The task session's part of the extension: `pi/index.ts` runs its hooks while the session is a task's. | `packages/agent-factory/src/pi/task-session.ts:185-202` |

<a id="interface-ASK_PARAMS"></a>

**`ASK_PARAMS`** · `packages/agent-factory/src/pi/task-session.ts:106-109` · constant · ×1 files · ×2 uses

```ts
export const ASK_PARAMS
```

The coder's `factory_ask_supervisor` parameters, shared with its thread tool (`agent-tools.ts`).

<a id="interface-NOTE_PARAMS"></a>

**`NOTE_PARAMS`** · `packages/agent-factory/src/pi/task-session.ts:112-117` · constant · ×1 files · ×2 uses

```ts
export const NOTE_PARAMS
```

The coder's `factory_note` parameters, shared with its thread tool (`agent-tools.ts`).

<a id="interface-createTaskSession"></a>

**`createTaskSession`** · `packages/agent-factory/src/pi/task-session.ts:205-484` · function · ×1 files · ×1 uses

```ts
export function createTaskSession(pi: ExtensionAPI, onTask: () => void): TaskSession
```

The task session of `pi`; `onTask` is told each time `/factory start` leaves the session holding a task.

<a id="interface-retitleSessionTask"></a>

**`retitleSessionTask`** · `packages/agent-factory/src/pi/task-session.ts:148-161` · function · ×1 files · ×1 uses

```ts
export async function retitleSessionTask(sessionId: string, title: string): Promise<void>
```

Sets the title of the task in the Pi session `sessionId`: its record and, for a wave's task, the wave's `update` event.

<a id="interface-sessionWave"></a>

**`sessionWave`** · `packages/agent-factory/src/pi/task-session.ts:128-145` · function · ×1 files · ×1 uses

```ts
export async function sessionWave(sessionId: string): Promise<{ id: string; mergeRefusal: string | null; testFiles: string[]; key: string | null; plan: string | null } | null>
```

The wave of the task in the Pi session `sessionId` (null: none) and why the task's merge must not land now
(`mergeRefusal`, null when it may; invariant 2): a task of a wave whose review began (`reviewBegan`) would bring commits
onto the wave's central branch that its gates and reviewer never saw, or that are lost once it merged. The plugin asks right before a task merges, so
no path (an action, a `/factory` command typed into the session, a resume) gets past it. A task outside a wave
merges as before. `testFiles`: the test files the wave's task names now, read at every call so a `tasks.update`
holds for the next round. `key` (null when the wave lists no such task) and `plan` name the task's gate runs and merge
in the run facts.

<a id="interface-TaskSession"></a>

**`TaskSession`** · `packages/agent-factory/src/pi/task-session.ts:185-202` · interface · ×0 files · ×0 uses

```ts
export interface TaskSession
```

The task session's part of the extension: `pi/index.ts` runs its hooks while the session is a task's.
