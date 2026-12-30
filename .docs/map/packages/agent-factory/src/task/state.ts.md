# `packages/agent-factory/src/task/state.ts`

Defines a task's states and log entries, rebuilds a task from its log and words the coder's feedback.

A task has no database: its session log holds `factory-*` entries, and its state, rounds, reviews, commit message and merge are folded from them. This file is that contract, used live by the process that runs the task and afterwards by the readers that rebuild it. It does no I/O.

Consumes:
- Session entries of type `custom` with a known `factory-*` name and their timestamps
- The user messages of a Pi coder's session, for the follow-ups
- The JSON payload of `/factory start`
- The reading and wording of review findings in `findings.ts`
- The check of a commit title and the composing of a task's commit message (`commitmsg.ts`)

Provides:
- Which states rest, which are final and which wait for the factory's own next step
- The reason prefix of a task blocked because it lost the engine, and the test for such a task resting without a runner
- The cause code of a blocked task, read from how its stored reason begins; `other` for no reason or one it does not know
- The task's snapshot: round, budget, last review, the rejecting finding ids of the last review that gave a verdict, failure, merge result, next commit message, notes and time spent
- The title of the task's next commit as far as it is known, null when its coder has to give one
- The shape of the merge intent, with the goal commits of a clean landing
- The rule that approves a review from its status and severities
- The minor findings of a review's round, as published
- The pool ids of the open question and of every handled message, where the log's entries carry one
- The messages sent to a task after its request, for its reviewer: a Pi coder's user messages, a thread coder's `factory-message` entries
- The shape of the entry that holds a coder's accepted hand-over (`coder_done`) with its id and round
- Feedback texts for failed gates, conflicts, protected paths, missing tests, missing header comments and review findings; the latter asks the coder to answer each finding as fixed, rejected or left open and says why one was kept open or upheld

Invariants:
- The same reducer tracks a task live and rebuilds it, so both must see every entry in order
- `SNAPSHOT_VERSION` must be raised with every change of the snapshot or the cached session summary, else old cached summaries are read as current
- Approval needs a review of status `ok` without a rejecting (critical or high) finding, whatever the reviewer claims
- Conflict and map rounds are never charged against the round budget; conflict rounds are counted in a row for a limit of their own, and a map round is flagged once for the whole task
- The open question, its structured ask and its pool id are cleared together by the next state other than `waiting_answer`

Facts:
- A `factory-hand-over` entry with `changes` sets the next commit message; one without leaves the snapshot as it is
- The task's own title is the commit's only while it has not merged and passes the commit-title check; else the coder's title counts, or the earlier message's, and without any the message is null
- `factory-commit-message` entries and the commit ask message stand only in logs of earlier releases, and are still folded
- A successful merge clears the commit message
- A review that judged nothing keeps the rejecting finding ids of the one before, so the coder can still answer them
- Recorded review findings are read on folding, so those of releases without finding ids come out in today's form
- The blocked cause hangs on the wording of the reasons other modules store: a reworded or new reason reads `other` until its prefix is listed here
- `reviewing` counts as resting although the factory acts next, so watchers must check the factory-turn flag too
- A merge intent is written before the irreversible merge step and cleared by the next state or merge entry; it is how a resumed session tells whether the merge landed
- Gate time is moved from the state it ran in to its own `gates` bucket
- Unknown `factory-*` entries are skipped
- A question or message entry without a pool id is from before the message pools: a waiting task then has a question but no question id, and a `factory-message` entry leaves the snapshot as it is
- `followUpMessages` must get a thread task's own log, not its merged transcript: there the factory's deliveries are user messages too
- Gate and other feedback is kept short because thread coders pay per token, each shortened text naming where the full detail is; review feedback is the exception and holds each rejecting finding whole
- `isFactoryPrompt` recognises the plain retry prompt by its exact text and the one after a failed merge by its opening words, so rewording those turns old ones into user messages

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](findings.ts.md)

## Imported by

- [`factory/preview_sample_plan.ts`](../../../../factory/preview_sample_plan.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](../central-worktree/sync.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](../plan/coder-kind.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](../plan/work-graph.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](../stats/insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](after-merge.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](coder-inbox.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/hand-over-text.ts`](hand-over-text.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](worktree-sync.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](../wave/wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isFinal`](#interface-isFinal) | constant | ×18 | ×23 |  | `packages/agent-factory/src/task/state.ts:32` |
| [`Snapshot`](#interface-Snapshot) | interface | ×7 | ×29 | What the extension knows about its task: rebuilt from the session's entries, updated with every entry it writes. | `packages/agent-factory/src/task/state.ts:126-181` |
| [`Task`](#interface-Task) | interface | ×6 | ×11 |  | `packages/agent-factory/src/task/state.ts:78-81` |
| [`isResting`](#interface-isResting) | constant | ×6 | ×13 |  | `packages/agent-factory/src/task/state.ts:30` |
| [`rebuild`](#interface-rebuild) | function | ×6 | ×8 | The task of a session branch, or undefined when the branch holds no `factory-task` entry. Unknown `factory-*` entries… | `packages/agent-factory/src/task/state.ts:324-332` |
| [`MergeIntentData`](#interface-MergeIntentData) | interface | ×5 | ×7 | Written right before the step of a merge that cannot be undone, so a session that dies during it can tell on resume… | `packages/agent-factory/src/task/state.ts:99-104` |
| [`INFRA_EXIT`](#interface-INFRA_EXIT) | constant | ×4 | ×5 | Exit code of a hook or gate whose environment is broken (missing packages, tools, services): not the coder's to fix. | `packages/agent-factory/src/task/state.ts:397` |
| [`Spent`](#interface-Spent) | type | ×4 | ×5 | Wall time by key of the closed spans (ms); `since`: when the open span began. Computed while folding, never stored. A… | `packages/agent-factory/src/task/state.ts:110` |
| [`CONFLICT_TASKS`](#interface-CONFLICT_TASKS) | constant | ×3 | ×4 | How many conflict rounds in a row a task gets, and conflict tasks (`conflict-&lt;n>`) a wave; the next conflict blocks it. | `packages/agent-factory/src/task/state.ts:394` |
| [`Draft`](#interface-Draft) | type | ×3 | ×22 |  | `packages/agent-factory/src/task/state.ts:231` |
| [`EntryType`](#interface-EntryType) | type | ×3 | ×4 |  | `packages/agent-factory/src/task/state.ts:213` |
| [`RecordedReview`](#interface-RecordedReview) | type | ×3 | ×4 | A review as a task's session holds it: its findings in the form of the release that wrote it. | `packages/agent-factory/src/task/state.ts:93` |
| [`StartPayload`](#interface-StartPayload) | interface | ×3 | ×7 |  | `packages/agent-factory/src/task/state.ts:65-76` |
| [`applyEntry`](#interface-applyEntry) | function | ×3 | ×5 |  | `packages/agent-factory/src/task/state.ts:318-321` |
| [`isEngineBlock`](#interface-isEngineBlock) | function | ×3 | ×3 |  | `packages/agent-factory/src/task/state.ts:38-40` |
| [`messageText`](#interface-messageText) | function | ×3 | ×8 | The text of a message's content (`contentText`). | `packages/agent-factory/src/task/state.ts:340-342` |
| [`minorFindings`](#interface-minorFindings) | function | ×3 | ×3 | The findings of a review's `round` that never start a fix round, as published. | `packages/agent-factory/src/task/state.ts:84-90` |
| [`passed`](#interface-passed) | function | ×3 | ×7 |  | `packages/agent-factory/src/task/state.ts:401-403` |
| [`stateDraft`](#interface-stateDraft) | function | ×3 | ×21 |  | `packages/agent-factory/src/task/state.ts:385-387` |
| [`ENGINE_REASON_PREFIX`](#interface-ENGINE_REASON_PREFIX) | constant | ×2 | ×2 | Starts the reason of a task blocked because it lost the engine. | `packages/agent-factory/src/task/state.ts:36` |
| [`EntryData`](#interface-EntryData) | interface | ×2 | ×3 | The data of each `custom` entry the extension writes, by its `customType`. | `packages/agent-factory/src/task/state.ts:192-211` |
| [`KILLED_EXIT`](#interface-KILLED_EXIT) | constant | ×2 | ×3 | The exit a gate fact holds for a step a signal ended. | `packages/agent-factory/src/task/state.ts:399` |
| [`SNAPSHOT_VERSION`](#interface-SNAPSHOT_VERSION) | constant | ×2 | ×3 | The shape of `Snapshot` in a cached session summary (`cache/sessions`): a cache of another version is read again. Raise… | `packages/agent-factory/src/task/state.ts:123` |
| [`START_PREFIX`](#interface-START_PREFIX) | constant | ×2 | ×4 | Begins the command that starts a task in its session; the payload's JSON follows it. | `packages/agent-factory/src/task/state.ts:468` |
| [`Trigger`](#interface-Trigger) | type | ×2 | ×4 |  | `packages/agent-factory/src/task/state.ts:33` |
| [`conflictFeedback`](#interface-conflictFeedback) | function | ×2 | ×4 | The task branch does not rebase cleanly onto `branch`: the conflicting files and how to resolve them. `leftOpen`: a… | `packages/agent-factory/src/task/state.ts:445-450` |
| [`customDraft`](#interface-customDraft) | function | ×2 | ×9 |  | `packages/agent-factory/src/task/state.ts:381-383` |
| [`parseStartPayload`](#interface-parseStartPayload) | function | ×2 | ×2 | The payload of `/factory start &lt;json>`, which `launchTask` wrote from resolved settings. Throws on a wrong one. | `packages/agent-factory/src/task/state.ts:471-476` |
| [`reviewVerdictFrom`](#interface-reviewVerdictFrom) | function | ×2 | ×2 | The verdict a review log records for a run: one that did not end `ok` judged nothing. | `packages/agent-factory/src/task/state.ts:411-414` |
| [`ANSWER_FINDINGS_ORDER`](#interface-ANSWER_FINDINGS_ORDER) | constant | ×1 | ×1 | What a coder is to do with the review findings it is given. | `packages/agent-factory/src/task/state.ts:457` |
| [`COMMIT_ASK_TYPE`](#interface-COMMIT_ASK_TYPE) | constant | ×1 | ×2 | The `custom_message` with which earlier releases asked the coder for the commit message. | `packages/agent-factory/src/task/state.ts:185` |
| [`CustomEntry`](#interface-CustomEntry) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/state.ts:215-219` |
| [`EntryDraft`](#interface-EntryDraft) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:221` |
| [`FEEDBACK_TYPE`](#interface-FEEDBACK_TYPE) | constant | ×1 | ×2 |  | `packages/agent-factory/src/task/state.ts:183` |
| [`FeedbackDraft`](#interface-FeedbackDraft) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/state.ts:223-229` |
| [`OUTPUT_TAIL_CHARS`](#interface-OUTPUT_TAIL_CHARS) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:189` |
| [`RETRY_PROMPT`](#interface-RETRY_PROMPT) | constant | ×1 | ×1 | The prompt of `/factory retry`. | `packages/agent-factory/src/task/state.ts:187` |
| [`approvedFrom`](#interface-approvedFrom) | function | ×1 | ×1 | `approved` is never the reviewer's own claim: it follows from the severities. | `packages/agent-factory/src/task/state.ts:406-408` |
| [`blockCause`](#interface-blockCause) | function | ×1 | ×1 | The cause of a blocked task's stored `reason`; `other` for one no release here writes, or none. | `packages/agent-factory/src/task/state.ts:61-63` |
| [`bulletList`](#interface-bulletList) | constant | ×1 | ×4 |  | `packages/agent-factory/src/task/state.ts:419` |
| [`closeSpan`](#interface-closeSpan) | function | ×1 | ×4 | Closes the open span at `at` and counts it for `key`. | `packages/agent-factory/src/task/state.ts:113-115` |
| [`commandFeedback`](#interface-commandFeedback) | function | ×1 | ×2 | A failed gate: its command, exit and the last lines of its output; the rerun, which books cores, shows the rest. | `packages/agent-factory/src/task/state.ts:422-427` |
| [`commitTitle`](#interface-commitTitle) | function | ×1 | ×1 | The title of the task's next commit as far as it is known; null: its coder has to give one. | `packages/agent-factory/src/task/state.ts:248-251` |
| [`conflictMarkersFeedback`](#interface-conflictMarkersFeedback) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:452-454` |
| [`feedbackDraft`](#interface-feedbackDraft) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:389-391` |
| [`followUpMessages`](#interface-followUpMessages) | function | ×1 | ×1 | The user's messages to the task of a session branch after its request, in order: the user `message` entries after the… | `packages/agent-factory/src/task/state.ts:355-375` |
| [`isFactoryPrompt`](#interface-isFactoryPrompt) | function | ×1 | ×2 | A user message the plugin sent itself: a `/factory` command or the prompt of `/factory retry`. | `packages/agent-factory/src/task/state.ts:345-347` |
| [`isFactoryTurn`](#interface-isFactoryTurn) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:31` |
| [`mergeFailedPrompt`](#interface-mergeFailedPrompt) | function | ×1 | ×1 | The prompt of `/factory retry` after a failed merge: no message the coder saw holds the merge's error. | `packages/agent-factory/src/task/state.ts:335-337` |
| [`missingHeadersFeedback`](#interface-missingHeadersFeedback) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:437-439` |
| [`missingTestsFeedback`](#interface-missingTestsFeedback) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:433-435` |
| [`protectedFeedback`](#interface-protectedFeedback) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:429-431` |
| [`reviewFeedback`](#interface-reviewFeedback) | function | ×1 | ×1 | The next round's feedback: the rejecting findings, each whole; the others never reach the coder as a round. A finding… | `packages/agent-factory/src/task/state.ts:463-465` |
| [`roundsUsed`](#interface-roundsUsed) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:377-379` |
| [`spentUntil`](#interface-spentUntil) | function | ×1 | ×1 | A task's wall time by state until `now`: the open span counts for its state, for `blocked` when its runner died, for… | `packages/agent-factory/src/task/state.ts:118-120` |
| [`isEntryType`](#interface-isEntryType) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/state.ts:314-316` |

<a id="interface-isFinal"></a>

**`isFinal`** · `packages/agent-factory/src/task/state.ts:32` · constant · ×18 files · ×23 uses

```ts
export const isFinal
```

<a id="interface-Snapshot"></a>

**`Snapshot`** · `packages/agent-factory/src/task/state.ts:126-181` · interface · ×7 files · ×29 uses

```ts
export interface Snapshot
```

What the extension knows about its task: rebuilt from the session's entries, updated with every entry it writes.

<a id="interface-Task"></a>

**`Task`** · `packages/agent-factory/src/task/state.ts:78-81` · interface · ×6 files · ×11 uses

```ts
export interface Task extends StartPayload, TaskData
```

<a id="interface-isResting"></a>

**`isResting`** · `packages/agent-factory/src/task/state.ts:30` · constant · ×6 files · ×13 uses

```ts
export const isResting
```

<a id="interface-rebuild"></a>

**`rebuild`** · `packages/agent-factory/src/task/state.ts:324-332` · function · ×6 files · ×8 uses

```ts
export function rebuild(entries: Iterable<{ type?: unknown }>): Snapshot | undefined
```

The task of a session branch, or undefined when the branch holds no `factory-task` entry. Unknown `factory-*` entries are skipped.

<a id="interface-MergeIntentData"></a>

**`MergeIntentData`** · `packages/agent-factory/src/task/state.ts:99-104` · interface · ×5 files · ×7 uses

```ts
export interface MergeIntentData
```

Written right before the step of a merge that cannot be undone, so a session that dies during it can tell on resume
whether the merge landed: `commit` is the commit the main branch moves to, `before` where it was.

<a id="interface-INFRA_EXIT"></a>

**`INFRA_EXIT`** · `packages/agent-factory/src/task/state.ts:397` · constant · ×4 files · ×5 uses

```ts
export const INFRA_EXIT
```

Exit code of a hook or gate whose environment is broken (missing packages, tools, services): not the coder's to fix.

<a id="interface-Spent"></a>

**`Spent`** · `packages/agent-factory/src/task/state.ts:110` · type · ×4 files · ×5 uses

```ts
export type Spent<K extends string>
```

Wall time by key of the closed spans (ms); `since`: when the open span began. Computed while folding, never stored.
A task's gate time moves from the state it ran in to `gates`.

<a id="interface-CONFLICT_TASKS"></a>

**`CONFLICT_TASKS`** · `packages/agent-factory/src/task/state.ts:394` · constant · ×3 files · ×4 uses

```ts
export const CONFLICT_TASKS
```

How many conflict rounds in a row a task gets, and conflict tasks (`conflict-<n>`) a wave; the next conflict blocks it.

<a id="interface-Draft"></a>

**`Draft`** · `packages/agent-factory/src/task/state.ts:231` · type · ×3 files · ×22 uses

```ts
export type Draft
```

<a id="interface-EntryType"></a>

**`EntryType`** · `packages/agent-factory/src/task/state.ts:213` · type · ×3 files · ×4 uses

```ts
export type EntryType
```

<a id="interface-RecordedReview"></a>

**`RecordedReview`** · `packages/agent-factory/src/task/state.ts:93` · type · ×3 files · ×4 uses

```ts
export type RecordedReview
```

A review as a task's session holds it: its findings in the form of the release that wrote it.

<a id="interface-StartPayload"></a>

**`StartPayload`** · `packages/agent-factory/src/task/state.ts:65-76` · interface · ×3 files · ×7 uses

```ts
export interface StartPayload extends Pick<TaskData, "request" | "title" | "settings" | "agents" | "role">
```

<a id="interface-applyEntry"></a>

**`applyEntry`** · `packages/agent-factory/src/task/state.ts:318-321` · function · ×3 files · ×5 uses

```ts
export function applyEntry<K extends EntryType>(snapshot: Snapshot | undefined, customType: K, data: EntryData[K], at = new Date().toISOString()): Snapshot | undefined
```

<a id="interface-isEngineBlock"></a>

**`isEngineBlock`** · `packages/agent-factory/src/task/state.ts:38-40` · function · ×3 files · ×3 uses

```ts
export function isEngineBlock(task: { state: State | null; reason: string | null; running: boolean }): boolean
```

<a id="interface-messageText"></a>

**`messageText`** · `packages/agent-factory/src/task/state.ts:340-342` · function · ×3 files · ×8 uses

```ts
export function messageText(message: { content?: unknown }): string
```

The text of a message's content (`contentText`).

<a id="interface-minorFindings"></a>

**`minorFindings`** · `packages/agent-factory/src/task/state.ts:84-90` · function · ×3 files · ×3 uses

```ts
export function minorFindings(round: number, recorded: readonly RecordedFinding[]): MinorFinding[]
```

The findings of a review's `round` that never start a fix round, as published.

<a id="interface-passed"></a>

**`passed`** · `packages/agent-factory/src/task/state.ts:401-403` · function · ×3 files · ×7 uses

```ts
export function passed(result: CommandResult): boolean
```

<a id="interface-stateDraft"></a>

**`stateDraft`** · `packages/agent-factory/src/task/state.ts:385-387` · function · ×3 files · ×21 uses

```ts
export function stateDraft(state: State, round: number, reason: string): CustomEntry<"factory-state">
```

<a id="interface-ENGINE_REASON_PREFIX"></a>

**`ENGINE_REASON_PREFIX`** · `packages/agent-factory/src/task/state.ts:36` · constant · ×2 files · ×2 uses

```ts
export const ENGINE_REASON_PREFIX
```

Starts the reason of a task blocked because it lost the engine.

<a id="interface-EntryData"></a>

**`EntryData`** · `packages/agent-factory/src/task/state.ts:192-211` · interface · ×2 files · ×3 uses

```ts
export interface EntryData
```

The data of each `custom` entry the extension writes, by its `customType`.

<a id="interface-KILLED_EXIT"></a>

**`KILLED_EXIT`** · `packages/agent-factory/src/task/state.ts:399` · constant · ×2 files · ×3 uses

```ts
export const KILLED_EXIT
```

The exit a gate fact holds for a step a signal ended.

<a id="interface-SNAPSHOT_VERSION"></a>

**`SNAPSHOT_VERSION`** · `packages/agent-factory/src/task/state.ts:123` · constant · ×2 files · ×3 uses

```ts
export const SNAPSHOT_VERSION
```

The shape of `Snapshot` in a cached session summary (`cache/sessions`): a cache of another version is read again. Raise it with every change of Snapshot or of the summary.

<a id="interface-START_PREFIX"></a>

**`START_PREFIX`** · `packages/agent-factory/src/task/state.ts:468` · constant · ×2 files · ×4 uses

```ts
export const START_PREFIX
```

Begins the command that starts a task in its session; the payload's JSON follows it.

<a id="interface-Trigger"></a>

**`Trigger`** · `packages/agent-factory/src/task/state.ts:33` · type · ×2 files · ×4 uses

```ts
export type Trigger
```

<a id="interface-conflictFeedback"></a>

**`conflictFeedback`** · `packages/agent-factory/src/task/state.ts:445-450` · function · ×2 files · ×4 uses

```ts
export function conflictFeedback(round: number, branch: string, files: string[], leftOpen: boolean, stack: string | null = null): string
```

The task branch does not rebase cleanly onto `branch`: the conflicting files and how to resolve them. `leftOpen`: a
rebase is still in progress in the task worktree, the coder finishes it.

<a id="interface-customDraft"></a>

**`customDraft`** · `packages/agent-factory/src/task/state.ts:381-383` · function · ×2 files · ×9 uses

```ts
export function customDraft<K extends EntryType>(customType: K, data: EntryData[K]): CustomEntry<K>
```

<a id="interface-parseStartPayload"></a>

**`parseStartPayload`** · `packages/agent-factory/src/task/state.ts:471-476` · function · ×2 files · ×2 uses

```ts
export function parseStartPayload(text: string): StartPayload
```

The payload of `/factory start <json>`, which `launchTask` wrote from resolved settings. Throws on a wrong one.

<a id="interface-reviewVerdictFrom"></a>

**`reviewVerdictFrom`** · `packages/agent-factory/src/task/state.ts:411-414` · function · ×2 files · ×2 uses

```ts
export function reviewVerdictFrom(status: ReviewStatus, findings: readonly Finding[]): "approved" | "rejected" | "failed"
```

The verdict a review log records for a run: one that did not end `ok` judged nothing.

<a id="interface-ANSWER_FINDINGS_ORDER"></a>

**`ANSWER_FINDINGS_ORDER`** · `packages/agent-factory/src/task/state.ts:457` · constant · ×1 files · ×1 uses

```ts
export const ANSWER_FINDINGS_ORDER
```

What a coder is to do with the review findings it is given.

<a id="interface-COMMIT_ASK_TYPE"></a>

**`COMMIT_ASK_TYPE`** · `packages/agent-factory/src/task/state.ts:185` · constant · ×1 files · ×2 uses

```ts
export const COMMIT_ASK_TYPE
```

The `custom_message` with which earlier releases asked the coder for the commit message.

<a id="interface-CustomEntry"></a>

**`CustomEntry`** · `packages/agent-factory/src/task/state.ts:215-219` · interface · ×1 files · ×2 uses

```ts
export interface CustomEntry<K extends EntryType>
```

<a id="interface-EntryDraft"></a>

**`EntryDraft`** · `packages/agent-factory/src/task/state.ts:221` · type · ×1 files · ×1 uses

```ts
export type EntryDraft
```

<a id="interface-FEEDBACK_TYPE"></a>

**`FEEDBACK_TYPE`** · `packages/agent-factory/src/task/state.ts:183` · constant · ×1 files · ×2 uses

```ts
export const FEEDBACK_TYPE
```

<a id="interface-FeedbackDraft"></a>

**`FeedbackDraft`** · `packages/agent-factory/src/task/state.ts:223-229` · interface · ×1 files · ×2 uses

```ts
export interface FeedbackDraft
```

<a id="interface-OUTPUT_TAIL_CHARS"></a>

**`OUTPUT_TAIL_CHARS`** · `packages/agent-factory/src/task/state.ts:189` · constant · ×1 files · ×1 uses

```ts
export const OUTPUT_TAIL_CHARS
```

<a id="interface-RETRY_PROMPT"></a>

**`RETRY_PROMPT`** · `packages/agent-factory/src/task/state.ts:187` · constant · ×1 files · ×1 uses

```ts
export const RETRY_PROMPT
```

The prompt of `/factory retry`.

<a id="interface-approvedFrom"></a>

**`approvedFrom`** · `packages/agent-factory/src/task/state.ts:406-408` · function · ×1 files · ×1 uses

```ts
export function approvedFrom(status: ReviewStatus, findings: readonly Finding[]): boolean
```

`approved` is never the reviewer's own claim: it follows from the severities.

<a id="interface-blockCause"></a>

**`blockCause`** · `packages/agent-factory/src/task/state.ts:61-63` · function · ×1 files · ×1 uses

```ts
export function blockCause(reason: string | null): WorkCause
```

The cause of a blocked task's stored `reason`; `other` for one no release here writes, or none.

<a id="interface-bulletList"></a>

**`bulletList`** · `packages/agent-factory/src/task/state.ts:419` · constant · ×1 files · ×4 uses

```ts
export const bulletList
```

<a id="interface-closeSpan"></a>

**`closeSpan`** · `packages/agent-factory/src/task/state.ts:113-115` · function · ×1 files · ×4 uses

```ts
export function closeSpan<K extends string>(spent: Spent<K>, key: K, at: string): Spent<K>
```

Closes the open span at `at` and counts it for `key`.

<a id="interface-commandFeedback"></a>

**`commandFeedback`** · `packages/agent-factory/src/task/state.ts:422-427` · function · ×1 files · ×2 uses

```ts
export function commandFeedback(round: number, argv: string[], result: Pick<CommandResult, "exitCode" | "output">): string
```

A failed gate: its command, exit and the last lines of its output; the rerun, which books cores, shows the rest.

<a id="interface-commitTitle"></a>

**`commitTitle`** · `packages/agent-factory/src/task/state.ts:248-251` · function · ×1 files · ×1 uses

```ts
export function commitTitle(snapshot: Snapshot): string | null
```

The title of the task's next commit as far as it is known; null: its coder has to give one.

<a id="interface-conflictMarkersFeedback"></a>

**`conflictMarkersFeedback`** · `packages/agent-factory/src/task/state.ts:452-454` · function · ×1 files · ×1 uses

```ts
export function conflictMarkersFeedback(round: number, files: string[]): string
```

<a id="interface-feedbackDraft"></a>

**`feedbackDraft`** · `packages/agent-factory/src/task/state.ts:389-391` · function · ×1 files · ×1 uses

```ts
export function feedbackDraft(round: number, trigger: Trigger, content: string): FeedbackDraft
```

<a id="interface-followUpMessages"></a>

**`followUpMessages`** · `packages/agent-factory/src/task/state.ts:355-375` · function · ×1 files · ×1 uses

```ts
export function followUpMessages(entries: Iterable<{ type: string }>): string[]
```

The user's messages to the task of a session branch after its request, in order: the user `message` entries after
the `factory-task` entry but the first (the request `/factory start` sends), `/factory` commands and the prompts of
`/factory retry`. Feedback is a `custom_message` entry and never one of them. A thread task's log holds no user
`message` entries: its messages are the `factory-message` entries.

<a id="interface-isFactoryPrompt"></a>

**`isFactoryPrompt`** · `packages/agent-factory/src/task/state.ts:345-347` · function · ×1 files · ×2 uses

```ts
export function isFactoryPrompt(text: string): boolean
```

A user message the plugin sent itself: a `/factory` command or the prompt of `/factory retry`.

<a id="interface-isFactoryTurn"></a>

**`isFactoryTurn`** · `packages/agent-factory/src/task/state.ts:31` · constant · ×1 files · ×1 uses

```ts
export const isFactoryTurn
```

<a id="interface-mergeFailedPrompt"></a>

**`mergeFailedPrompt`** · `packages/agent-factory/src/task/state.ts:335-337` · function · ×1 files · ×1 uses

```ts
export function mergeFailedPrompt(error: string): string
```

The prompt of `/factory retry` after a failed merge: no message the coder saw holds the merge's error.

<a id="interface-missingHeadersFeedback"></a>

**`missingHeadersFeedback`** · `packages/agent-factory/src/task/state.ts:437-439` · function · ×1 files · ×1 uses

```ts
export function missingHeadersFeedback(round: number, files: string[]): string
```

<a id="interface-missingTestsFeedback"></a>

**`missingTestsFeedback`** · `packages/agent-factory/src/task/state.ts:433-435` · function · ×1 files · ×1 uses

```ts
export function missingTestsFeedback(round: number, files: string[]): string
```

<a id="interface-protectedFeedback"></a>

**`protectedFeedback`** · `packages/agent-factory/src/task/state.ts:429-431` · function · ×1 files · ×1 uses

```ts
export function protectedFeedback(round: number, paths: string[]): string
```

<a id="interface-reviewFeedback"></a>

**`reviewFeedback`** · `packages/agent-factory/src/task/state.ts:463-465` · function · ×1 files · ×1 uses

```ts
export function reviewFeedback(round: number, findings: readonly Finding[], earlier: readonly EarlierFinding[] = [], rulings: readonly FindingRuling[] = []): string
```

The next round's feedback: the rejecting findings, each whole; the others never reach the coder as a round. A finding
the reviewer kept open (`earlier`) or its wave's orchestrator upheld (`rulings`) says why.

<a id="interface-roundsUsed"></a>

**`roundsUsed`** · `packages/agent-factory/src/task/state.ts:377-379` · function · ×1 files · ×1 uses

```ts
export function roundsUsed(snapshot: Snapshot): number
```

<a id="interface-spentUntil"></a>

**`spentUntil`** · `packages/agent-factory/src/task/state.ts:118-120` · function · ×1 files · ×1 uses

```ts
export function spentUntil(snapshot: Snapshot, interrupted: boolean, now: string): Spent<State | "gates">["ms"]
```

A task's wall time by state until `now`: the open span counts for its state, for `blocked` when its runner died, for none once final.

<a id="interface-isEntryType"></a>

**`isEntryType`** · `packages/agent-factory/src/task/state.ts:314-316` · function · ×0 files · ×0 uses

```ts
export function isEntryType(value: string): value is EntryType
```
