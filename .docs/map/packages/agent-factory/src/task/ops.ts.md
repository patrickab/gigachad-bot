# `packages/agent-factory/src/task/ops.ts`

Carries out what happens to one factory task: start, retry, cancel, take a message, end a round, merge.

A task's coder runs either inside Pi or as a thread on the agent engine. Both hosts call these operations, so both follow the same task states and round steps. They tie the round pipeline to git, the task's log and the wave (a group of tasks merged together) it belongs to. A task no process works is cancelled here too, with only what recording its entries takes.

Consumes:
- A host adapter for everything host-specific: writing log entries, messaging the coder, idle state, the task's wave, setting its title
- `factory.yaml` and the coder prompt as they stand at the task's base commit, read once per run
- The JSON payload of `/factory start` and the wave reviewer's verdict in `/factory reviewed`

Provides:
- Expected failures of a task command come back as `{ ok: false }` instead of an exception; showing them is the host's job
- One decision on what a message does in each task state, shared by both coder hosts; the sender (`launch.ts`) and the runner's inbox check the state themselves before a message gets here
- A round's end in two calls: `endRound` runs its steps, `settleRun` rests the task and says whether its merge is due
- One rule for the gates of a task's merge, which the push after a lone task's merge passes too
- Recovery of a task whose session died: a merge that landed is recorded as merged, anything else ends `blocked`
- Cancel of a task its host holds: it kills the running command group and the task's scouts; an idle task ends `cancelled` here, a round or merge in flight ends itself
- Cancel of a task no process works, from its log and branch: a landed merge is recorded as merged, a final state stays, any other ends `cancelled`; it throws when git cannot tell whether an interrupted merge landed

Invariants:
- An entry written to the log must also go through the snapshot's reducer, else the snapshot is wrong: `record` does both; the Pi host applies the reducer itself for the entries of a round's end, which Pi appends, and for timeouts
- A wave's refusal to merge is asked right before the merge: nothing may reach the wave's central branch once its review began
- Only a task outside a wave pushes its target, runs `hooks.after_land`, renders the module map, writes a changelog entry and triggers the sync of dependent worktrees
- A verdict applies only while the task is `reviewing` in the named round, so a repeated delivery changes nothing
- A task's merge asks for no stale-note check: stale map notes never refuse it
- A cancel applies to the task (end state or abort) before it awaits the end of the scouts: a run that settles during an await must find the cancel applied

State:
- The snapshot, the run's config files, the command runner and the merge a wave review's verdict started live in memory in `TaskSession`; the log is the lasting copy

Facts:
- The start checks payload, git, config and model before its first entry; a failure while the first message is built comes after the task is recorded `running` and is only returned as an error
- A task cancelled before its runner recorded it is first recorded as its start would have, from the stored start command and the branch tip, so a later retry finds it in the log
- `/factory cancel` ends the task's scouts itself, since no `tasks.cancel` does it for a task Pi holds
- The answer to an open question continues the same round without a rebase; another message that opens a run on a resting task commits the worktree and rebases it first
- A rebase still in progress in the folder when a run opens is kept as it is and opens a `conflict` round; one left when the runner ended is aborted before, as the next runner's slot is prepared
- A task on a stack commit (built on another task's unmerged work) is not rebased when a run opens: only its merge takes it off the stack
- A merge runs `gates` and `task_gates`; for a wave's task `gates_at_task_merge: false` drops `gates`, and its tests are only the files it changed. The wave runs `merge_gates`
- Fast-lane tasks ran no gates in their rounds, so their merge must not skip any as already passed
- The coder is asked for a commit message when the title is not conventional, on a follow-up run after a merge, or, outside a wave, whenever the repository keeps a changelog
- Files changed since the commit message was asked for void the answer: the round's steps run again
- The coder's commit subject becomes the title of a task launched with a plain-words title, unless the task already merged once
- When git cannot tell whether an interrupted merge landed, a resume ends the task `blocked` with an `infra:` reason, since a retry could repeat a landed merge
- A rebase of an interrupted merge that a resume cannot abort is named in the task's `interrupted` reason
- A failed map render or an `after_land` hook that does not start never undoes the merge: the task stays `done` and its reason names the cause
- A task record that cannot be read after the merge does not stop the push or the hook: they name no session, and the reason says so
- The main checkout's `git status` is recorded at the start, so a round that changed nothing in the worktree ends `blocked` instead of `done` when a coder left work there by mistake; it is not looked at when the worktree has a change, and a file already listed with the same status at the start is not noticed
- After `disposed` is set a merge in flight writes no more entries; the next session start reconciles the task
- Confirming carried map notes and logging map use after a round never block the task: a failure of either is only printed to stderr

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/draft.ts`](../base/draft.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](after-merge.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/map-gaps.ts`](map-gaps.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](upstream.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OpsDeps`](#interface-OpsDeps) | interface | ×3 | ×5 | The session state and the Pi capabilities the operations use. | `packages/agent-factory/src/task/ops.ts:92-120` |
| [`CommitAsk`](#interface-CommitAsk) | type | ×2 | ×3 | The commit message ask of a passed round awaiting the coder's answer: the state it passed into, the tree that passed. | `packages/agent-factory/src/task/ops.ts:129` |
| [`OpResult`](#interface-OpResult) | type | ×2 | ×5 |  | `packages/agent-factory/src/task/ops.ts:69` |
| [`askSupervisor`](#interface-askSupervisor) | function | ×2 | ×2 | The coder's question to its partner: the task rests in `waiting_answer` until it is answered. `message`: its id in the… | `packages/agent-factory/src/task/ops.ts:172-175` |
| [`conflictMessage`](#interface-conflictMessage) | function | ×2 | ×3 | The feedback message of a `conflict` round that opens a run. | `packages/agent-factory/src/task/ops.ts:142-144` |
| [`endRound`](#interface-endRound) | function | ×2 | ×4 | The steps of the round a coder run ended, not aborted: `stopReason` blocks it as it is (an agent error, the output… | `packages/agent-factory/src/task/ops.ts:362-387` |
| [`finishMerge`](#interface-finishMerge) | function | ×2 | ×2 | The merge of a task in `merging`, with the entries it ends in. Started without being awaited, from `agent_settled`… | `packages/agent-factory/src/task/ops.ts:427-447` |
| [`hasChangedSince`](#interface-hasChangedSince) | function | ×2 | ×2 | Whether the coder changed files since the ask: a message for what passed is then none for its change. | `packages/agent-factory/src/task/ops.ts:353-355` |
| [`newTaskSession`](#interface-newTaskSession) | function | ×2 | ×3 |  | `packages/agent-factory/src/task/ops.ts:137-139` |
| [`record`](#interface-record) | function | ×2 | ×5 | Appends an entry and keeps the snapshot in step with it. | `packages/agent-factory/src/task/ops.ts:147-150` |
| [`resumeAnswered`](#interface-resumeAnswered) | function | ×2 | ×2 | The message that answers the open question: the coder continues the same round. Unlike `startRun` it opens no round… | `packages/agent-factory/src/task/ops.ts:181-184` |
| [`resumeTask`](#interface-resumeTask) | function | ×2 | ×2 | A task the session went down under: a merge that landed is recorded, anything else ends `blocked`/`interrupted`. A… | `packages/agent-factory/src/task/ops.ts:526-542` |
| [`routeMessage`](#interface-routeMessage) | function | ×2 | ×3 | Routes a message to the task `current`; the one place that decides it for both coder hosts. `waveId` is asked only for… | `packages/agent-factory/src/task/ops.ts:240-251` |
| [`runTaskVerb`](#interface-runTaskVerb) | function | ×2 | ×2 | A `/factory` task verb (`args` without `/factory`): start, init, retry, cancel, reviewed. | `packages/agent-factory/src/task/ops.ts:408-420` |
| [`settleRun`](#interface-settleRun) | function | ×2 | ×5 | Rests the task after its coder run ended for good: `ended` is the state the run's round steps left (undefined: none ran… | `packages/agent-factory/src/task/ops.ts:394-405` |
| [`startRun`](#interface-startRun) | function | ×2 | ×3 |  | `packages/agent-factory/src/task/ops.ts:160-166` |
| [`taskFiles`](#interface-taskFiles) | function | ×2 | ×2 | The rules of the current run, read once per run from the task's base. | `packages/agent-factory/src/task/ops.ts:187-191` |
| [`worktreeSection`](#interface-worktreeSection) | function | ×2 | ×2 | The task worktree section of the coder's context: where its work goes. | `packages/agent-factory/src/task/ops.ts:132-135` |
| [`MessageRoute`](#interface-MessageRoute) | type | ×1 | ×2 | What a message to the task does, by its state; the host applies it in its own way: | `packages/agent-factory/src/task/ops.ts:228-234` |
| [`RecordingDeps`](#interface-RecordingDeps) | type | ×1 | ×1 | What recording a task's entries takes of its host: all there is for a task no process works. | `packages/agent-factory/src/task/ops.ts:123-126` |
| [`STATUS_KEY`](#interface-STATUS_KEY) | constant | ×1 | ×1 | Shows what the pipeline does: set while a round, a review or a merge runs. | `packages/agent-factory/src/task/ops.ts:65` |
| [`cancelLeftTask`](#interface-cancelLeftTask) | function | ×1 | ×1 | Cancels a task no process works, from its log and repository alone: a merge that landed is recorded as `resumeTask`… | `packages/agent-factory/src/task/ops.ts:548-556` |
| [`endState`](#interface-endState) | function | ×1 | ×4 |  | `packages/agent-factory/src/task/ops.ts:152-154` |
| [`CoderMessage`](#interface-CoderMessage) | type | ×0 | ×0 | A feedback message to the coder, as `pi.sendMessage` and `before_agent_start` take it. | `packages/agent-factory/src/task/ops.ts:75` |
| [`LIVENESS_KEY`](#interface-LIVENESS_KEY) | constant | ×0 | ×0 | genai-host keeps a session with this status from idle eviction. A merge sets it: it runs without an agent run. | `packages/agent-factory/src/task/ops.ts:67` |
| [`RunOpening`](#interface-RunOpening) | type | ×0 | ×0 | What a run opens with: `conflict`, the feedback of a rebase that conflicts (the run opens with a `conflict` round), or… | `packages/agent-factory/src/task/ops.ts:72` |
| [`TaskSession`](#interface-TaskSession) | interface | ×0 | ×0 | The task state of one session, shared by the operations and the event handlers. | `packages/agent-factory/src/task/ops.ts:78-89` |
| [`applyReviewed`](#interface-applyReviewed) | function | ×0 | ×0 | The wave reviewer's verdict on this task (`/factory reviewed {round, review}`, `review-each.ts`): applied only while… | `packages/agent-factory/src/task/ops.ts:621-644` |
| [`cancelTask`](#interface-cancelTask) | function | ×0 | ×0 | Kills the running command group and the task's scouts. A merge or a round in flight ends itself `cancelled`, an idle… | `packages/agent-factory/src/task/ops.ts:666-683` |
| [`initConfig`](#interface-initConfig) | function | ×0 | ×0 | The draft `factory.yaml` into the repo's main checkout, uncommitted. Needs no task, never overwrites. | `packages/agent-factory/src/task/ops.ts:686-696` |
| [`openRun`](#interface-openRun) | function | ×0 | ×0 | The checks before a run opens on a task at rest: a rebase in progress (the coder's) is left as it is and gets a… | `packages/agent-factory/src/task/ops.ts:198-218` |
| [`pipelineSteps`](#interface-pipelineSteps) | function | ×0 | ×0 | `renderFailed`: told why the module map was not rendered into the landing of a task outside a wave; without it none is… | `packages/agent-factory/src/task/ops.ts:281-350` |
| [`recordDrafts`](#interface-recordDrafts) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/ops.ts:156-158` |
| [`retryTask`](#interface-retryTask) | function | ×0 | ×0 | Another coder turn on a blocked or cancelled task. | `packages/agent-factory/src/task/ops.ts:647-663` |
| [`startTask`](#interface-startTask) | function | ×0 | ×0 | Records the task of a `{"request", "title", "settings"}` payload and starts the coder. | `packages/agent-factory/src/task/ops.ts:578-612` |
| [`taskMergeGates`](#interface-taskMergeGates) | function | ×0 | ×0 | The gates of a task's merge, and of the push after a lone task's. Every task merges on `task_gates`, the tests its… | `packages/agent-factory/src/task/ops.ts:274-278` |

<a id="interface-OpsDeps"></a>

**`OpsDeps`** · `packages/agent-factory/src/task/ops.ts:92-120` · interface · ×3 files · ×5 uses

```ts
export interface OpsDeps
```

The session state and the Pi capabilities the operations use.

<a id="interface-CommitAsk"></a>

**`CommitAsk`** · `packages/agent-factory/src/task/ops.ts:129` · type · ×2 files · ×3 uses

```ts
export type CommitAsk
```

The commit message ask of a passed round awaiting the coder's answer: the state it passed into, the tree that passed.

<a id="interface-OpResult"></a>

**`OpResult`** · `packages/agent-factory/src/task/ops.ts:69` · type · ×2 files · ×5 uses

```ts
export type OpResult
```

<a id="interface-askSupervisor"></a>

**`askSupervisor`** · `packages/agent-factory/src/task/ops.ts:172-175` · function · ×2 files · ×2 uses

```ts
export function askSupervisor(deps: OpsDeps, current: Snapshot, text: string, ask?: DecisionAsk, message?: string): void
```

The coder's question to its partner: the task rests in `waiting_answer` until it is answered. `message`: its id in the
coder's pool, absent for a task the factory has no record of, whose coder has no pool.

<a id="interface-conflictMessage"></a>

**`conflictMessage`** · `packages/agent-factory/src/task/ops.ts:142-144` · function · ×2 files · ×3 uses

```ts
export function conflictMessage(round: number, content: string): CoderMessage
```

The feedback message of a `conflict` round that opens a run.

<a id="interface-endRound"></a>

**`endRound`** · `packages/agent-factory/src/task/ops.ts:362-387` · function · ×2 files · ×4 uses

```ts
export async function endRound(deps: OpsDeps, current: Snapshot, run: { stopReason: string | null; commitMessage: CommitMessage | null }, asked: CommitAsk | undefined): Promise<{ result: RoundResult; commitAsk?: CommitAsk }>
```

The steps of the round a coder run ended, not aborted: `stopReason` blocks it as it is (an agent error, the output
limit); else `commitMessage`, what the coder handed over for the open commit message ask `asked` (null: nothing accepted),
unless the coder changed files with it, else the round's pipeline. Answers its entries and, for a passed round, its commit message ask.

<a id="interface-finishMerge"></a>

**`finishMerge`** · `packages/agent-factory/src/task/ops.ts:427-447` · function · ×2 files · ×2 uses

```ts
export async function finishMerge(deps: OpsDeps, current: Snapshot): Promise<void>
```

The merge of a task in `merging`, with the entries it ends in. Started without being awaited, from `agent_settled`
after a passed `auto` round and from `applyReviewed`. A rebase that conflicts, or a merge gate that fails on the
rebased branch, sends its feedback, which starts the coder's round unless the run's rounds are used up.

<a id="interface-hasChangedSince"></a>

**`hasChangedSince`** · `packages/agent-factory/src/task/ops.ts:353-355` · function · ×2 files · ×2 uses

```ts
export async function hasChangedSince(deps: OpsDeps, asked: CommitAsk): Promise<boolean>
```

Whether the coder changed files since the ask: a message for what passed is then none for its change.

<a id="interface-newTaskSession"></a>

**`newTaskSession`** · `packages/agent-factory/src/task/ops.ts:137-139` · function · ×2 files · ×3 uses

```ts
export function newTaskSession(): TaskSession
```

<a id="interface-record"></a>

**`record`** · `packages/agent-factory/src/task/ops.ts:147-150` · function · ×2 files · ×5 uses

```ts
export function record<K extends EntryType>(deps: RecordingDeps, customType: K, data: EntryData[K]): void
```

Appends an entry and keeps the snapshot in step with it.

<a id="interface-resumeAnswered"></a>

**`resumeAnswered`** · `packages/agent-factory/src/task/ops.ts:181-184` · function · ×2 files · ×2 uses

```ts
export function resumeAnswered(deps: OpsDeps, current: Snapshot): void
```

The message that answers the open question: the coder continues the same round. Unlike `startRun` it opens no round
(the run's budget stays spent) and `openRun` does not come first, so the worktree is neither squashed nor rebased.

<a id="interface-resumeTask"></a>

**`resumeTask`** · `packages/agent-factory/src/task/ops.ts:526-542` · function · ×2 files · ×2 uses

```ts
export async function resumeTask(deps: OpsDeps, current: Snapshot): Promise<void>
```

A task the session went down under: a merge that landed is recorded, anything else ends `blocked`/`interrupted`. A
rebase a dead merge leaves in progress is aborted; one that cannot be is named in the reason. When whether the merge landed cannot be told (git or factory.yaml
fails), the task ends `blocked` with an `infra:` reason instead: reading it as not landed would retry a landed merge.

<a id="interface-routeMessage"></a>

**`routeMessage`** · `packages/agent-factory/src/task/ops.ts:240-251` · function · ×2 files · ×3 uses

```ts
export async function routeMessage(deps: OpsDeps, current: Snapshot, waveId: () => Promise<string | null>): Promise<MessageRoute>
```

Routes a message to the task `current`; the one place that decides it for both coder hosts. `waveId` is asked only
for a resting task. A resting task's run is checked (`openRun`) here, which throws what `openRun` throws.

<a id="interface-runTaskVerb"></a>

**`runTaskVerb`** · `packages/agent-factory/src/task/ops.ts:408-420` · function · ×2 files · ×2 uses

```ts
export async function runTaskVerb(deps: OpsDeps, args: string): Promise<OpResult>
```

A `/factory` task verb (`args` without `/factory`): start, init, retry, cancel, reviewed.

<a id="interface-settleRun"></a>

**`settleRun`** · `packages/agent-factory/src/task/ops.ts:394-405` · function · ×2 files · ×5 uses

```ts
export function settleRun(deps: OpsDeps, current: Snapshot, ended: State | undefined, aborted: boolean): boolean
```

Rests the task after its coder run ended for good: `ended` is the state the run's round steps left (undefined: none
ran or a later entry moved it), `aborted` whether the run was aborted. True when the round passed and its merge is
due: the caller starts `finishMerge`.

<a id="interface-startRun"></a>

**`startRun`** · `packages/agent-factory/src/task/ops.ts:160-166` · function · ×2 files · ×3 uses

```ts
export function startRun(deps: OpsDeps, current: Snapshot, trigger: Trigger, { conflict }: RunOpening): void
```

<a id="interface-taskFiles"></a>

**`taskFiles`** · `packages/agent-factory/src/task/ops.ts:187-191` · function · ×2 files · ×2 uses

```ts
export function taskFiles(deps: RecordingDeps, task: Task): Promise<TaskFiles>
```

The rules of the current run, read once per run from the task's base.

<a id="interface-worktreeSection"></a>

**`worktreeSection`** · `packages/agent-factory/src/task/ops.ts:132-135` · function · ×2 files · ×2 uses

```ts
export async function worktreeSection(cwd: string): Promise<string>
```

The task worktree section of the coder's context: where its work goes.

<a id="interface-MessageRoute"></a>

**`MessageRoute`** · `packages/agent-factory/src/task/ops.ts:228-234` · type · ×1 files · ×2 uses

```ts
export type MessageRoute
```

What a message to the task does, by its state; the host applies it in its own way:
- `merging`, `done`: refused (a done task of a wave, `refusesDone`)
- `answer`: the answer to the open question, `resumeAnswered` continues its round
- `into_round`: the task is not resting, the message goes into its running round
- `opens`: a resting task, `startRun` opens a run with `opening`
- `blocked`: the opening failed, the task already ended `blocked` with `reason`

<a id="interface-RecordingDeps"></a>

**`RecordingDeps`** · `packages/agent-factory/src/task/ops.ts:123-126` · type · ×1 files · ×1 uses

```ts
export type RecordingDeps
```

What recording a task's entries takes of its host: all there is for a task no process works.

<a id="interface-STATUS_KEY"></a>

**`STATUS_KEY`** · `packages/agent-factory/src/task/ops.ts:65` · constant · ×1 files · ×1 uses

```ts
export const STATUS_KEY
```

Shows what the pipeline does: set while a round, a review or a merge runs.

<a id="interface-cancelLeftTask"></a>

**`cancelLeftTask`** · `packages/agent-factory/src/task/ops.ts:548-556` · function · ×1 files · ×1 uses

```ts
export async function cancelLeftTask(deps: RecordingDeps, taskRecord: TaskRecord): Promise<void>
```

Cancels a task no process works, from its log and repository alone: a merge that landed is recorded as `resumeTask`
does, any other open state ends `cancelled`, a final one stays. Throws when whether the merge landed cannot be told.

<a id="interface-endState"></a>

**`endState`** · `packages/agent-factory/src/task/ops.ts:152-154` · function · ×1 files · ×4 uses

```ts
export function endState(deps: RecordingDeps, current: Snapshot, state: State, reason: string): void
```

<a id="interface-CoderMessage"></a>

**`CoderMessage`** · `packages/agent-factory/src/task/ops.ts:75` · type · ×0 files · ×0 uses

```ts
export type CoderMessage
```

A feedback message to the coder, as `pi.sendMessage` and `before_agent_start` take it.

<a id="interface-LIVENESS_KEY"></a>

**`LIVENESS_KEY`** · `packages/agent-factory/src/task/ops.ts:67` · constant · ×0 files · ×0 uses

```ts
export const LIVENESS_KEY
```

genai-host keeps a session with this status from idle eviction. A merge sets it: it runs without an agent run.

<a id="interface-RunOpening"></a>

**`RunOpening`** · `packages/agent-factory/src/task/ops.ts:72` · type · ×0 files · ×0 uses

```ts
export type RunOpening
```

What a run opens with: `conflict`, the feedback of a rebase that conflicts (the run opens with a `conflict` round), or `failed`, why none opens.

<a id="interface-TaskSession"></a>

**`TaskSession`** · `packages/agent-factory/src/task/ops.ts:78-89` · interface · ×0 files · ×0 uses

```ts
export interface TaskSession
```

The task state of one session, shared by the operations and the event handlers.

<a id="interface-applyReviewed"></a>

**`applyReviewed`** · `packages/agent-factory/src/task/ops.ts:621-644` · function · ×0 files · ×0 uses

```ts
export async function applyReviewed(deps: OpsDeps, current: Snapshot, json: string): Promise<OpResult>
```

The wave reviewer's verdict on this task (`/factory reviewed {round, review}`, `review-each.ts`): applied only while
the task rests `reviewing` in that round, so a verdict delivered twice changes nothing. Approved: the merge starts
(`task_gates`, commit, merge into the wave's central branch); a critical or high finding: the next round, its feedback
starts the coder; out of rounds or no verdict: `blocked` (`reviewedDrafts`). `review` null: the task gets no review
and merges.

<a id="interface-cancelTask"></a>

**`cancelTask`** · `packages/agent-factory/src/task/ops.ts:666-683` · function · ×0 files · ×0 uses

```ts
export async function cancelTask(deps: OpsDeps, current: Snapshot): Promise<OpResult>
```

Kills the running command group and the task's scouts. A merge or a round in flight ends itself `cancelled`, an idle task is cancelled here.

<a id="interface-initConfig"></a>

**`initConfig`** · `packages/agent-factory/src/task/ops.ts:686-696` · function · ×0 files · ×0 uses

```ts
export function initConfig(deps: OpsDeps): Promise<OpResult>
```

The draft `factory.yaml` into the repo's main checkout, uncommitted. Needs no task, never overwrites.

<a id="interface-openRun"></a>

**`openRun`** · `packages/agent-factory/src/task/ops.ts:198-218` · function · ×0 files · ×0 uses

```ts
export async function openRun(deps: OpsDeps, current: Snapshot): Promise<RunOpening>
```

The checks before a run opens on a task at rest: a rebase in progress (the coder's) is left as it is and gets a
`conflict` round, else the worktree is committed and rebased onto the target branch, a conflicting rebase aborted
into a `conflict` round, any other failure of it returned as `failed`.

<a id="interface-pipelineSteps"></a>

**`pipelineSteps`** · `packages/agent-factory/src/task/ops.ts:281-350` · function · ×0 files · ×0 uses

```ts
export function pipelineSteps(deps: OpsDeps, task: Task, taskFilesNow: TaskFiles, liveness: boolean, renderFailed?: (reason: string) => void): PipelineSteps
```

`renderFailed`: told why the module map was not rendered into the landing of a task outside a wave; without it none is rendered.

<a id="interface-recordDrafts"></a>

**`recordDrafts`** · `packages/agent-factory/src/task/ops.ts:156-158` · function · ×0 files · ×0 uses

```ts
export function recordDrafts(deps: RecordingDeps, drafts: Draft[]): void
```

<a id="interface-retryTask"></a>

**`retryTask`** · `packages/agent-factory/src/task/ops.ts:647-663` · function · ×0 files · ×0 uses

```ts
export async function retryTask(deps: OpsDeps, current: Snapshot): Promise<OpResult>
```

Another coder turn on a blocked or cancelled task.

<a id="interface-startTask"></a>

**`startTask`** · `packages/agent-factory/src/task/ops.ts:578-612` · function · ×0 files · ×0 uses

```ts
export function startTask(deps: OpsDeps, json: string): Promise<OpResult>
```

Records the task of a `{"request", "title", "settings"}` payload and starts the coder.

<a id="interface-taskMergeGates"></a>

**`taskMergeGates`** · `packages/agent-factory/src/task/ops.ts:274-278` · function · ×0 files · ×0 uses

```ts
export function taskMergeGates(config: FactoryConfig, { lane }: Pick<Task["settings"], "lane">, isOfWave: boolean): GateRequirement
```

The gates of a task's merge, and of the push after a lone task's. Every task merges on `task_gates`, the tests its change
reaches; a wave's only on the test files it changed (`ownTests`), as the wave runs the suites once, after its review.
- `gates` (the type check) too, unless `gates_at_task_merge: false` drops them for a wave's task: its rounds ran them and
  the wave's `merge_gates` catch what integration breaks. A task outside a wave lands on its target, so it keeps them
- A fast-lane task's rounds ran no gates, so none of them is skipped
