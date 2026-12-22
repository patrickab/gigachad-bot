# `packages/agent-factory/src/task/ops.ts`

The operations of a factory task (start, retry, cancel, init) and the run bookkeeping they share with the event…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/draft.ts`](../base/draft.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/map-gaps.ts`](map-gaps.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CommitAsk`](#interface-CommitAsk) | type | ×2 | ×2 | The commit message ask of a passed round awaiting the coder's answer: the state it passed into, the tree that passed. | `packages/agent-factory/src/task/ops.ts:105` |
| [`OpResult`](#interface-OpResult) | type | ×2 | ×5 |  | `packages/agent-factory/src/task/ops.ts:57` |
| [`OpsDeps`](#interface-OpsDeps) | interface | ×2 | ×5 | The session state and the Pi capabilities the operations use. | `packages/agent-factory/src/task/ops.ts:78-102` |
| [`askSupervisor`](#interface-askSupervisor) | function | ×2 | ×2 | The coder's question to the supervisor (`factory_ask_supervisor`): the task rests in `waiting_answer` until the next… | `packages/agent-factory/src/task/ops.ts:145-148` |
| [`conflictMessage`](#interface-conflictMessage) | function | ×2 | ×2 | The feedback message of a `conflict` round that opens a run. | `packages/agent-factory/src/task/ops.ts:118-120` |
| [`endRound`](#interface-endRound) | function | ×2 | ×2 | The steps of the round a coder run ended, not aborted: `stopReason` blocks it as it is (an agent error, the output… | `packages/agent-factory/src/task/ops.ts:283-308` |
| [`endState`](#interface-endState) | function | ×2 | ×4 |  | `packages/agent-factory/src/task/ops.ts:128-130` |
| [`finishMerge`](#interface-finishMerge) | function | ×2 | ×2 | The merge of a task in `merging`, with the entries it ends in. Started without being awaited, from `agent_settled`… | `packages/agent-factory/src/task/ops.ts:348-368` |
| [`newTaskSession`](#interface-newTaskSession) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/ops.ts:113-115` |
| [`openRun`](#interface-openRun) | function | ×2 | ×2 | The checks before a run opens on a task at rest: a rebase in progress (the coder's) is left as it is and gets a… | `packages/agent-factory/src/task/ops.ts:171-191` |
| [`record`](#interface-record) | function | ×2 | ×5 | Appends an entry and keeps the snapshot in step with it. | `packages/agent-factory/src/task/ops.ts:123-126` |
| [`resumeAnswered`](#interface-resumeAnswered) | function | ×2 | ×2 | The message that answers the open question: the coder continues the same round. Unlike `startRun` it opens no round… | `packages/agent-factory/src/task/ops.ts:154-157` |
| [`resumeTask`](#interface-resumeTask) | function | ×2 | ×2 | A task the session went down under: a merge that landed is recorded, anything else ends `blocked`/`interrupted`. A… | `packages/agent-factory/src/task/ops.ts:441-454` |
| [`runTaskVerb`](#interface-runTaskVerb) | function | ×2 | ×2 | A `/factory` task verb (`args` without `/factory`): start, init, retry, cancel, reviewed. | `packages/agent-factory/src/task/ops.ts:329-341` |
| [`settleRun`](#interface-settleRun) | function | ×2 | ×2 | Rests the task after its coder run ended for good: `ended` is the state the run's round steps left (undefined: none ran… | `packages/agent-factory/src/task/ops.ts:315-326` |
| [`startRun`](#interface-startRun) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/ops.ts:136-142` |
| [`taskFiles`](#interface-taskFiles) | function | ×2 | ×2 | The rules of the current run, read once per run from the task's base. | `packages/agent-factory/src/task/ops.ts:160-164` |
| [`worktreeSection`](#interface-worktreeSection) | function | ×2 | ×2 | The task's worktree section of the coder's context: where its work goes. | `packages/agent-factory/src/task/ops.ts:108-111` |
| [`RunOpening`](#interface-RunOpening) | type | ×1 | ×1 | What a run opens with: `conflict`, the feedback of a rebase that conflicts (the run opens with a `conflict` round), or… | `packages/agent-factory/src/task/ops.ts:60` |
| [`STATUS_KEY`](#interface-STATUS_KEY) | constant | ×1 | ×1 | Shows what the pipeline does: set while a round, a review or a merge runs. | `packages/agent-factory/src/task/ops.ts:53` |
| [`CoderMessage`](#interface-CoderMessage) | type | ×0 | ×0 | A feedback message to the coder, as `pi.sendMessage` and `before_agent_start` take it. | `packages/agent-factory/src/task/ops.ts:63` |
| [`LIVENESS_KEY`](#interface-LIVENESS_KEY) | constant | ×0 | ×0 | pi-host keeps a session with this status from idle eviction. A merge sets it: it runs without an agent run. | `packages/agent-factory/src/task/ops.ts:55` |
| [`TaskSession`](#interface-TaskSession) | interface | ×0 | ×0 | The task state of one session, shared by the operations and the event handlers. | `packages/agent-factory/src/task/ops.ts:66-75` |
| [`applyReviewed`](#interface-applyReviewed) | function | ×0 | ×0 | The wave reviewer's verdict on this task (`/factory reviewed {round, review}`, `review-each.ts`): applied only while… | `packages/agent-factory/src/task/ops.ts:507-530` |
| [`cancelTask`](#interface-cancelTask) | function | ×0 | ×0 | Kills the running command group. A merge or a round in flight ends itself `cancelled`, an idle task is cancelled here. | `packages/agent-factory/src/task/ops.ts:552-567` |
| [`initConfig`](#interface-initConfig) | function | ×0 | ×0 | The draft `factory.yaml` into the repo's main checkout, uncommitted. Needs no task, never overwrites. | `packages/agent-factory/src/task/ops.ts:570-580` |
| [`pipelineSteps`](#interface-pipelineSteps) | function | ×0 | ×0 | `renderFailed`: told why the module map was not rendered into the landing of a task outside a wave; without it none is… | `packages/agent-factory/src/task/ops.ts:208-276` |
| [`recordDrafts`](#interface-recordDrafts) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/ops.ts:132-134` |
| [`retryTask`](#interface-retryTask) | function | ×0 | ×0 | Another coder turn on a blocked or cancelled task. | `packages/agent-factory/src/task/ops.ts:533-549` |
| [`startTask`](#interface-startTask) | function | ×0 | ×0 | Records the task of a `{"request", "title", "settings"}` payload and starts the coder. | `packages/agent-factory/src/task/ops.ts:465-499` |

<a id="interface-CommitAsk"></a>

**`CommitAsk`** · `packages/agent-factory/src/task/ops.ts:105` · type · ×2 files · ×2 uses

```ts
export type CommitAsk
```

The commit message ask of a passed round awaiting the coder's answer: the state it passed into, the tree that passed.

<a id="interface-OpResult"></a>

**`OpResult`** · `packages/agent-factory/src/task/ops.ts:57` · type · ×2 files · ×5 uses

```ts
export type OpResult
```

<a id="interface-OpsDeps"></a>

**`OpsDeps`** · `packages/agent-factory/src/task/ops.ts:78-102` · interface · ×2 files · ×5 uses

```ts
export interface OpsDeps
```

The session state and the Pi capabilities the operations use.

<a id="interface-askSupervisor"></a>

**`askSupervisor`** · `packages/agent-factory/src/task/ops.ts:145-148` · function · ×2 files · ×2 uses

```ts
export function askSupervisor(deps: OpsDeps, current: Snapshot, text: string, ask?: DecisionAsk): void
```

The coder's question to the supervisor (`factory_ask_supervisor`): the task rests in `waiting_answer` until the next message.

<a id="interface-conflictMessage"></a>

**`conflictMessage`** · `packages/agent-factory/src/task/ops.ts:118-120` · function · ×2 files · ×2 uses

```ts
export function conflictMessage(round: number, content: string): CoderMessage
```

The feedback message of a `conflict` round that opens a run.

<a id="interface-endRound"></a>

**`endRound`** · `packages/agent-factory/src/task/ops.ts:283-308` · function · ×2 files · ×2 uses

```ts
export async function endRound(deps: OpsDeps, current: Snapshot, run: { stopReason: string | null; answer: string }, asked: CommitAsk | undefined): Promise<{ result: RoundResult; commitAsk?: CommitAsk }>
```

The steps of the round a coder run ended, not aborted: `stopReason` blocks it as it is (an agent error, the output
limit); else the answer `answer` (the run's last text) to the open commit message ask `asked`, unless the coder
changed files with it, else the round's pipeline. Answers its entries and, for a passed round, its commit message ask.

<a id="interface-endState"></a>

**`endState`** · `packages/agent-factory/src/task/ops.ts:128-130` · function · ×2 files · ×4 uses

```ts
export function endState(deps: OpsDeps, current: Snapshot, state: State, reason: string): void
```

<a id="interface-finishMerge"></a>

**`finishMerge`** · `packages/agent-factory/src/task/ops.ts:348-368` · function · ×2 files · ×2 uses

```ts
export async function finishMerge(deps: OpsDeps, current: Snapshot): Promise<void>
```

The merge of a task in `merging`, with the entries it ends in. Started without being awaited, from `agent_settled`
after a passed `auto` round and from `applyReviewed`. A rebase that conflicts, or a merge gate that fails on the
rebased branch, sends its feedback, which starts the coder's round unless the run's rounds are used up.

<a id="interface-newTaskSession"></a>

**`newTaskSession`** · `packages/agent-factory/src/task/ops.ts:113-115` · function · ×2 files · ×2 uses

```ts
export function newTaskSession(): TaskSession
```

<a id="interface-openRun"></a>

**`openRun`** · `packages/agent-factory/src/task/ops.ts:171-191` · function · ×2 files · ×2 uses

```ts
export async function openRun(deps: OpsDeps, current: Snapshot): Promise<RunOpening>
```

The checks before a run opens on a task at rest: a rebase in progress (the coder's) is left as it is and gets a
`conflict` round, else the worktree is committed and rebased onto the target branch, a conflicting rebase aborted
into a `conflict` round, any other failure of it returned as `failed`.

<a id="interface-record"></a>

**`record`** · `packages/agent-factory/src/task/ops.ts:123-126` · function · ×2 files · ×5 uses

```ts
export function record<K extends EntryType>(deps: OpsDeps, customType: K, data: EntryData[K]): void
```

Appends an entry and keeps the snapshot in step with it.

<a id="interface-resumeAnswered"></a>

**`resumeAnswered`** · `packages/agent-factory/src/task/ops.ts:154-157` · function · ×2 files · ×2 uses

```ts
export function resumeAnswered(deps: OpsDeps, current: Snapshot): void
```

The message that answers the open question: the coder continues the same round. Unlike `startRun` it opens no round
(the run's budget stays spent) and `openRun` does not come first, so the worktree is neither squashed nor rebased.

<a id="interface-resumeTask"></a>

**`resumeTask`** · `packages/agent-factory/src/task/ops.ts:441-454` · function · ×2 files · ×2 uses

```ts
export async function resumeTask(deps: OpsDeps, current: Snapshot): Promise<void>
```

A task the session went down under: a merge that landed is recorded, anything else ends `blocked`/`interrupted`. A
rebase a dead merge leaves in progress is aborted. When whether the merge landed cannot be told (git or factory.yaml
fails), the task ends `blocked` with an `infra:` reason instead: reading it as not landed would retry a landed merge.

<a id="interface-runTaskVerb"></a>

**`runTaskVerb`** · `packages/agent-factory/src/task/ops.ts:329-341` · function · ×2 files · ×2 uses

```ts
export async function runTaskVerb(deps: OpsDeps, args: string): Promise<OpResult>
```

A `/factory` task verb (`args` without `/factory`): start, init, retry, cancel, reviewed.

<a id="interface-settleRun"></a>

**`settleRun`** · `packages/agent-factory/src/task/ops.ts:315-326` · function · ×2 files · ×2 uses

```ts
export function settleRun(deps: OpsDeps, current: Snapshot, ended: State | undefined, aborted: boolean): boolean
```

Rests the task after its coder run ended for good: `ended` is the state the run's round steps left (undefined: none
ran or a later entry moved it), `aborted` whether the run was aborted. True when the round passed and its merge is
due: the caller starts `finishMerge`.

<a id="interface-startRun"></a>

**`startRun`** · `packages/agent-factory/src/task/ops.ts:136-142` · function · ×2 files · ×2 uses

```ts
export function startRun(deps: OpsDeps, current: Snapshot, trigger: Trigger, { conflict }: RunOpening): void
```

<a id="interface-taskFiles"></a>

**`taskFiles`** · `packages/agent-factory/src/task/ops.ts:160-164` · function · ×2 files · ×2 uses

```ts
export function taskFiles(deps: OpsDeps, task: Task): Promise<TaskFiles>
```

The rules of the current run, read once per run from the task's base.

<a id="interface-worktreeSection"></a>

**`worktreeSection`** · `packages/agent-factory/src/task/ops.ts:108-111` · function · ×2 files · ×2 uses

```ts
export async function worktreeSection(cwd: string): Promise<string>
```

The task's worktree section of the coder's context: where its work goes.

<a id="interface-RunOpening"></a>

**`RunOpening`** · `packages/agent-factory/src/task/ops.ts:60` · type · ×1 files · ×1 uses

```ts
export type RunOpening
```

What a run opens with: `conflict`, the feedback of a rebase that conflicts (the run opens with a `conflict` round), or `failed`, why none opens.

<a id="interface-STATUS_KEY"></a>

**`STATUS_KEY`** · `packages/agent-factory/src/task/ops.ts:53` · constant · ×1 files · ×1 uses

```ts
export const STATUS_KEY
```

Shows what the pipeline does: set while a round, a review or a merge runs.

<a id="interface-CoderMessage"></a>

**`CoderMessage`** · `packages/agent-factory/src/task/ops.ts:63` · type · ×0 files · ×0 uses

```ts
export type CoderMessage
```

A feedback message to the coder, as `pi.sendMessage` and `before_agent_start` take it.

<a id="interface-LIVENESS_KEY"></a>

**`LIVENESS_KEY`** · `packages/agent-factory/src/task/ops.ts:55` · constant · ×0 files · ×0 uses

```ts
export const LIVENESS_KEY
```

pi-host keeps a session with this status from idle eviction. A merge sets it: it runs without an agent run.

<a id="interface-TaskSession"></a>

**`TaskSession`** · `packages/agent-factory/src/task/ops.ts:66-75` · interface · ×0 files · ×0 uses

```ts
export interface TaskSession
```

The task state of one session, shared by the operations and the event handlers.

<a id="interface-applyReviewed"></a>

**`applyReviewed`** · `packages/agent-factory/src/task/ops.ts:507-530` · function · ×0 files · ×0 uses

```ts
export async function applyReviewed(deps: OpsDeps, current: Snapshot, json: string): Promise<OpResult>
```

The wave reviewer's verdict on this task (`/factory reviewed {round, review}`, `review-each.ts`): applied only while
the task rests `reviewing` in that round, so a verdict delivered twice changes nothing. Approved: the merge starts
(`task_gates`, commit, merge into the wave's branch); a blocker or major finding: the next round, its feedback
starts the coder; out of rounds or no verdict: `blocked` (`reviewedDrafts`).

<a id="interface-cancelTask"></a>

**`cancelTask`** · `packages/agent-factory/src/task/ops.ts:552-567` · function · ×0 files · ×0 uses

```ts
export async function cancelTask(deps: OpsDeps, current: Snapshot): Promise<OpResult>
```

Kills the running command group. A merge or a round in flight ends itself `cancelled`, an idle task is cancelled here.

<a id="interface-initConfig"></a>

**`initConfig`** · `packages/agent-factory/src/task/ops.ts:570-580` · function · ×0 files · ×0 uses

```ts
export function initConfig(deps: OpsDeps): Promise<OpResult>
```

The draft `factory.yaml` into the repo's main checkout, uncommitted. Needs no task, never overwrites.

<a id="interface-pipelineSteps"></a>

**`pipelineSteps`** · `packages/agent-factory/src/task/ops.ts:208-276` · function · ×0 files · ×0 uses

```ts
export function pipelineSteps(deps: OpsDeps, task: Task, taskFilesNow: TaskFiles, liveness: boolean, renderFailed?: (reason: string) => void): PipelineSteps
```

`renderFailed`: told why the module map was not rendered into the landing of a task outside a wave; without it none is rendered.

<a id="interface-recordDrafts"></a>

**`recordDrafts`** · `packages/agent-factory/src/task/ops.ts:132-134` · function · ×0 files · ×0 uses

```ts
export function recordDrafts(deps: OpsDeps, drafts: Draft[]): void
```

<a id="interface-retryTask"></a>

**`retryTask`** · `packages/agent-factory/src/task/ops.ts:533-549` · function · ×0 files · ×0 uses

```ts
export async function retryTask(deps: OpsDeps, current: Snapshot): Promise<OpResult>
```

Another coder turn on a blocked or cancelled task.

<a id="interface-startTask"></a>

**`startTask`** · `packages/agent-factory/src/task/ops.ts:465-499` · function · ×0 files · ×0 uses

```ts
export function startTask(deps: OpsDeps, json: string): Promise<OpResult>
```

Records the task of a `{"request", "title", "settings"}` payload and starts the coder.
