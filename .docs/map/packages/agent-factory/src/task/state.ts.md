# `packages/agent-factory/src/task/state.ts`

Defines a task's states and log entries, rebuilds a task from its log and words the coder's feedback.

A task has no database: its session log holds `factory-*` entries, and its state, rounds, reviews and merge are folded from them. This file is that contract, used live by the process that runs the task and afterwards by the readers that rebuild it. It does no I/O.

Consumes:
- Session entries of type `custom` with a known `factory-*` name and their timestamps
- The user messages of a Pi coder's session, for the follow-ups
- The JSON payload of `/factory start`

Provides:
- Which states rest, which are final and which wait for the factory's own next step
- The task's snapshot: round, budget, last review, failure, merge result, notes and time spent
- The messages sent to a task after its request, for its reviewer: a Pi coder's user messages, a thread coder's `factory-message` entries
- Feedback texts for failed gates, conflicts, protected paths, missing tests, map gaps and review findings

Invariants:
- The same reducer tracks a task live and rebuilds it, so both must see every entry in order
- `SNAPSHOT_VERSION` must be raised with every change of the snapshot or the cached session summary, else old cached summaries are read as current
- Approval needs a review of status `ok` whose findings are all minor: a blocker or major one rejects, whatever the reviewer claims
- Conflict and map rounds are never charged against the round budget; each kind is counted in a row for a limit of its own

Facts:
- A conflict round between two map rounds of one run does not reset the map count, else the two uncharged kinds could alternate without end; one that opens a run on a resting task does
- `reviewing` counts as resting although the factory acts next, so watchers must check the factory-turn flag too
- A merge intent is written before the irreversible merge step and cleared by the next state or merge entry; it is how a resumed session tells whether the merge landed
- Gate time is moved from the state it ran in to its own `gates` bucket
- Unknown `factory-*` entries are skipped
- A `factory-message` entry leaves the snapshot as it is
- `followUpMessages` must get a thread task's own log, not its merged transcript: there the factory's deliveries are user messages too
- Feedback is kept short because thread coders pay per token; each shortened text names where the full detail is
- Review feedback gives the coder only the first line of each blocker and major finding
- `isFactoryPrompt` recognises the plain retry prompt by its exact text and the one after a failed merge by its opening words, so rewording those turns old ones into user messages

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/map-gaps.ts`](map-gaps.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/central/land.ts`](../central/land.ts.md)
- [`packages/agent-factory/src/central/proof.ts`](../central/proof.ts.md)
- [`packages/agent-factory/src/central/sync.ts`](../central/sync.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](../stats/insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](after-merge.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](commit-writer.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](core-test-kit.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](reviewer.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](tool-outbox.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](worktree-sync.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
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
| [`isFinal`](#interface-isFinal) | constant | ×15 | ×19 |  | `packages/agent-factory/src/task/state.ts:30` |
| [`rebuild`](#interface-rebuild) | function | ×8 | ×10 | The task of a session branch, or undefined when the branch holds no `factory-task` entry. Unknown `factory-*` entries… | `packages/agent-factory/src/task/state.ts:315-323` |
| [`Snapshot`](#interface-Snapshot) | interface | ×6 | ×29 | What the extension knows about its task: rebuilt from the session's entries, updated with every entry it writes. | `packages/agent-factory/src/task/state.ts:138-192` |
| [`isResting`](#interface-isResting) | constant | ×6 | ×12 |  | `packages/agent-factory/src/task/state.ts:28` |
| [`GateData`](#interface-GateData) | type | ×5 | ×9 | A gate step of a round (`gates`), a merge (`merge_gates`) or an `after_merge` hook, as the session stores it. | `packages/agent-factory/src/task/state.ts:74` |
| [`Task`](#interface-Task) | interface | ×5 | ×8 |  | `packages/agent-factory/src/task/state.ts:57-66` |
| [`messageText`](#interface-messageText) | function | ×5 | ×7 | The text parts of a message's content (a string, or parts of which only `text` ones count), joined by newlines. | `packages/agent-factory/src/task/state.ts:331-335` |
| [`MergeIntentData`](#interface-MergeIntentData) | interface | ×4 | ×6 | Written right before the step of a merge that cannot be undone, so a session that dies during it can tell on resume… | `packages/agent-factory/src/task/state.ts:99-102` |
| [`Spent`](#interface-Spent) | type | ×4 | ×5 | Wall time by key of the closed spans (ms); `since`: when the open span began. Computed while folding, never stored. A… | `packages/agent-factory/src/task/state.ts:122` |
| [`StateData`](#interface-StateData) | interface | ×4 | ×6 |  | `packages/agent-factory/src/task/state.ts:112-116` |
| [`TaskAgents`](#interface-TaskAgents) | interface | ×4 | ×4 | A task's launches, written once by `launchTask`: they do not change between rounds. | `packages/agent-factory/src/task/state.ts:36-38` |
| [`COMMIT_ASK_TYPE`](#interface-COMMIT_ASK_TYPE) | constant | ×3 | ×3 | The `custom_message` that asks the coder for the commit message once the last round passed. | `packages/agent-factory/src/task/state.ts:196` |
| [`CONFLICT_TASKS`](#interface-CONFLICT_TASKS) | constant | ×3 | ×4 | How many conflict rounds in a row a task gets, and conflict tasks (`conflict-&lt;n>`) a wave; the next conflict blocks it. | `packages/agent-factory/src/task/state.ts:387` |
| [`Draft`](#interface-Draft) | type | ×3 | ×23 |  | `packages/agent-factory/src/task/state.ts:247` |
| [`INFRA_EXIT`](#interface-INFRA_EXIT) | constant | ×3 | ×4 | Exit code of a hook or gate whose environment is broken (missing packages, tools, services): not the coder's to fix. | `packages/agent-factory/src/task/state.ts:393` |
| [`ReviewData`](#interface-ReviewData) | interface | ×3 | ×3 |  | `packages/agent-factory/src/task/state.ts:80-93` |
| [`Trigger`](#interface-Trigger) | type | ×3 | ×5 |  | `packages/agent-factory/src/task/state.ts:32` |
| [`passed`](#interface-passed) | function | ×3 | ×7 |  | `packages/agent-factory/src/task/state.ts:397-399` |
| [`EntryData`](#interface-EntryData) | interface | ×2 | ×3 | The data of each `custom` entry the extension writes, by its `customType`. | `packages/agent-factory/src/task/state.ts:203-219` |
| [`EntryType`](#interface-EntryType) | type | ×2 | ×3 |  | `packages/agent-factory/src/task/state.ts:221` |
| [`KILLED_EXIT`](#interface-KILLED_EXIT) | constant | ×2 | ×3 | The exit a gate fact holds for a step a signal ended. | `packages/agent-factory/src/task/state.ts:395` |
| [`ReviewStatus`](#interface-ReviewStatus) | type | ×2 | ×3 |  | `packages/agent-factory/src/task/state.ts:33` |
| [`SNAPSHOT_VERSION`](#interface-SNAPSHOT_VERSION) | constant | ×2 | ×3 | The shape of `Snapshot` in a cached session summary (`cache/sessions`): a cache of another version is read again. Raise… | `packages/agent-factory/src/task/state.ts:135` |
| [`StartPayload`](#interface-StartPayload) | interface | ×2 | ×4 |  | `packages/agent-factory/src/task/state.ts:40-55` |
| [`applyEntry`](#interface-applyEntry) | function | ×2 | ×3 |  | `packages/agent-factory/src/task/state.ts:309-312` |
| [`approvedFrom`](#interface-approvedFrom) | function | ×2 | ×2 | `approved` is never the reviewer's own claim: it follows from the severities. Only a blocker or major finding rejects. | `packages/agent-factory/src/task/state.ts:402-404` |
| [`conflictFeedback`](#interface-conflictFeedback) | function | ×2 | ×4 | The task branch does not rebase cleanly onto `branch`: the conflicting files and how to resolve them. `leftOpen`: a… | `packages/agent-factory/src/task/state.ts:448-453` |
| [`customDraft`](#interface-customDraft) | function | ×2 | ×10 |  | `packages/agent-factory/src/task/state.ts:374-376` |
| [`isFactoryTurn`](#interface-isFactoryTurn) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/state.ts:29` |
| [`minorFindings`](#interface-minorFindings) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/state.ts:76-78` |
| [`stateDraft`](#interface-stateDraft) | function | ×2 | ×22 |  | `packages/agent-factory/src/task/state.ts:378-380` |
| [`CommitAskDraft`](#interface-CommitAskDraft) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:239-245` |
| [`CustomEntry`](#interface-CustomEntry) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/state.ts:223-227` |
| [`FEEDBACK_TYPE`](#interface-FEEDBACK_TYPE) | constant | ×1 | ×2 |  | `packages/agent-factory/src/task/state.ts:194` |
| [`FeedbackDraft`](#interface-FeedbackDraft) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/state.ts:231-237` |
| [`MAX_MAP_ROUNDS`](#interface-MAX_MAP_ROUNDS) | constant | ×1 | ×1 | How many map rounds in a row a task gets; the next one blocks it. | `packages/agent-factory/src/task/state.ts:390` |
| [`OUTPUT_TAIL_CHARS`](#interface-OUTPUT_TAIL_CHARS) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:200` |
| [`RETRY_PROMPT`](#interface-RETRY_PROMPT) | constant | ×1 | ×1 | The prompt of `/factory retry`. | `packages/agent-factory/src/task/state.ts:198` |
| [`RoundData`](#interface-RoundData) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/state.ts:68-71` |
| [`closeSpan`](#interface-closeSpan) | function | ×1 | ×4 | Closes the open span at `at` and counts it for `key`. | `packages/agent-factory/src/task/state.ts:125-127` |
| [`commandFeedback`](#interface-commandFeedback) | function | ×1 | ×2 | A failed gate: its command, exit and the last lines of its output; the rerun, which books cores, shows the rest. | `packages/agent-factory/src/task/state.ts:415-420` |
| [`conflictMarkersFeedback`](#interface-conflictMarkersFeedback) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:455-457` |
| [`feedbackDraft`](#interface-feedbackDraft) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:382-384` |
| [`followUpMessages`](#interface-followUpMessages) | function | ×1 | ×1 | The user's messages to the task of a session branch after its request, in order: the user `message` entries after the… | `packages/agent-factory/src/task/state.ts:348-368` |
| [`isFactoryPrompt`](#interface-isFactoryPrompt) | function | ×1 | ×2 | A user message the plugin sent itself: a `/factory` command or the prompt of `/factory retry`. | `packages/agent-factory/src/task/state.ts:338-340` |
| [`mapGapsFeedback`](#interface-mapGapsFeedback) | function | ×1 | ×2 | The map gaps of the change (`mapGaps`): the files to give a header comment and the overviews and notes to confirm or… | `packages/agent-factory/src/task/state.ts:431-442` |
| [`mergeFailedPrompt`](#interface-mergeFailedPrompt) | function | ×1 | ×1 | The prompt of `/factory retry` after a failed merge: no message the coder saw holds the merge's error. | `packages/agent-factory/src/task/state.ts:326-328` |
| [`missingTestsFeedback`](#interface-missingTestsFeedback) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:426-428` |
| [`parseStartPayload`](#interface-parseStartPayload) | function | ×1 | ×1 | The payload of `/factory start &lt;json>`, which `launchTask` wrote from resolved settings. Throws on a wrong one. | `packages/agent-factory/src/task/state.ts:477-482` |
| [`protectedFeedback`](#interface-protectedFeedback) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:422-424` |
| [`rejectingLines`](#interface-rejectingLines) | function | ×1 | ×1 | The blocker and major findings, one line each. | `packages/agent-factory/src/task/state.ts:469-474` |
| [`reviewFeedback`](#interface-reviewFeedback) | function | ×1 | ×1 | The next round's feedback: the blocker and major findings only, minor ones never reach the coder as a round. Each… | `packages/agent-factory/src/task/state.ts:463-466` |
| [`roundsUsed`](#interface-roundsUsed) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:370-372` |
| [`spentUntil`](#interface-spentUntil) | function | ×1 | ×1 | A task's wall time by state until `now`: the open span counts for its state, for `blocked` when its runner died, for… | `packages/agent-factory/src/task/state.ts:130-132` |
| [`EntryDraft`](#interface-EntryDraft) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/state.ts:229` |
| [`GatePhase`](#interface-GatePhase) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/state.ts:31` |
| [`QuestionData`](#interface-QuestionData) | interface | ×0 | ×0 | What the coder asked the supervisor with `factory_ask_supervisor`. | `packages/agent-factory/src/task/state.ts:105-110` |
| [`isEntryType`](#interface-isEntryType) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/state.ts:305-307` |

<a id="interface-isFinal"></a>

**`isFinal`** · `packages/agent-factory/src/task/state.ts:30` · constant · ×15 files · ×19 uses

```ts
export const isFinal
```

<a id="interface-rebuild"></a>

**`rebuild`** · `packages/agent-factory/src/task/state.ts:315-323` · function · ×8 files · ×10 uses

```ts
export function rebuild(entries: Iterable<{ type?: unknown }>): Snapshot | undefined
```

The task of a session branch, or undefined when the branch holds no `factory-task` entry. Unknown `factory-*` entries are skipped.

<a id="interface-Snapshot"></a>

**`Snapshot`** · `packages/agent-factory/src/task/state.ts:138-192` · interface · ×6 files · ×29 uses

```ts
export interface Snapshot
```

What the extension knows about its task: rebuilt from the session's entries, updated with every entry it writes.

<a id="interface-isResting"></a>

**`isResting`** · `packages/agent-factory/src/task/state.ts:28` · constant · ×6 files · ×12 uses

```ts
export const isResting
```

<a id="interface-GateData"></a>

**`GateData`** · `packages/agent-factory/src/task/state.ts:74` · type · ×5 files · ×9 uses

```ts
export type GateData
```

A gate step of a round (`gates`), a merge (`merge_gates`) or an `after_merge` hook, as the session stores it.

<a id="interface-Task"></a>

**`Task`** · `packages/agent-factory/src/task/state.ts:57-66` · interface · ×5 files · ×8 uses

```ts
export interface Task extends StartPayload
```

<a id="interface-messageText"></a>

**`messageText`** · `packages/agent-factory/src/task/state.ts:331-335` · function · ×5 files · ×7 uses

```ts
export function messageText(message: { content?: unknown }): string
```

The text parts of a message's content (a string, or parts of which only `text` ones count), joined by newlines.

<a id="interface-MergeIntentData"></a>

**`MergeIntentData`** · `packages/agent-factory/src/task/state.ts:99-102` · interface · ×4 files · ×6 uses

```ts
export interface MergeIntentData
```

Written right before the step of a merge that cannot be undone, so a session that dies during it can tell on resume
whether the merge landed: `commit` is the commit the main branch moves to, `before` where it was.

<a id="interface-Spent"></a>

**`Spent`** · `packages/agent-factory/src/task/state.ts:122` · type · ×4 files · ×5 uses

```ts
export type Spent<K extends string>
```

Wall time by key of the closed spans (ms); `since`: when the open span began. Computed while folding, never stored.
A task's gate time moves from the state it ran in to `gates`.

<a id="interface-StateData"></a>

**`StateData`** · `packages/agent-factory/src/task/state.ts:112-116` · interface · ×4 files · ×6 uses

```ts
export interface StateData
```

<a id="interface-TaskAgents"></a>

**`TaskAgents`** · `packages/agent-factory/src/task/state.ts:36-38` · interface · ×4 files · ×4 uses

```ts
export interface TaskAgents
```

A task's launches, written once by `launchTask`: they do not change between rounds.

<a id="interface-COMMIT_ASK_TYPE"></a>

**`COMMIT_ASK_TYPE`** · `packages/agent-factory/src/task/state.ts:196` · constant · ×3 files · ×3 uses

```ts
export const COMMIT_ASK_TYPE
```

The `custom_message` that asks the coder for the commit message once the last round passed.

<a id="interface-CONFLICT_TASKS"></a>

**`CONFLICT_TASKS`** · `packages/agent-factory/src/task/state.ts:387` · constant · ×3 files · ×4 uses

```ts
export const CONFLICT_TASKS
```

How many conflict rounds in a row a task gets, and conflict tasks (`conflict-<n>`) a wave; the next conflict blocks it.

<a id="interface-Draft"></a>

**`Draft`** · `packages/agent-factory/src/task/state.ts:247` · type · ×3 files · ×23 uses

```ts
export type Draft
```

<a id="interface-INFRA_EXIT"></a>

**`INFRA_EXIT`** · `packages/agent-factory/src/task/state.ts:393` · constant · ×3 files · ×4 uses

```ts
export const INFRA_EXIT
```

Exit code of a hook or gate whose environment is broken (missing packages, tools, services): not the coder's to fix.

<a id="interface-ReviewData"></a>

**`ReviewData`** · `packages/agent-factory/src/task/state.ts:80-93` · interface · ×3 files · ×3 uses

```ts
export interface ReviewData
```

<a id="interface-Trigger"></a>

**`Trigger`** · `packages/agent-factory/src/task/state.ts:32` · type · ×3 files · ×5 uses

```ts
export type Trigger
```

<a id="interface-passed"></a>

**`passed`** · `packages/agent-factory/src/task/state.ts:397-399` · function · ×3 files · ×7 uses

```ts
export function passed(result: CommandResult): boolean
```

<a id="interface-EntryData"></a>

**`EntryData`** · `packages/agent-factory/src/task/state.ts:203-219` · interface · ×2 files · ×3 uses

```ts
export interface EntryData
```

The data of each `custom` entry the extension writes, by its `customType`.

<a id="interface-EntryType"></a>

**`EntryType`** · `packages/agent-factory/src/task/state.ts:221` · type · ×2 files · ×3 uses

```ts
export type EntryType
```

<a id="interface-KILLED_EXIT"></a>

**`KILLED_EXIT`** · `packages/agent-factory/src/task/state.ts:395` · constant · ×2 files · ×3 uses

```ts
export const KILLED_EXIT
```

The exit a gate fact holds for a step a signal ended.

<a id="interface-ReviewStatus"></a>

**`ReviewStatus`** · `packages/agent-factory/src/task/state.ts:33` · type · ×2 files · ×3 uses

```ts
export type ReviewStatus
```

<a id="interface-SNAPSHOT_VERSION"></a>

**`SNAPSHOT_VERSION`** · `packages/agent-factory/src/task/state.ts:135` · constant · ×2 files · ×3 uses

```ts
export const SNAPSHOT_VERSION
```

The shape of `Snapshot` in a cached session summary (`cache/sessions`): a cache of another version is read again. Raise it with every change of Snapshot or of the summary.

<a id="interface-StartPayload"></a>

**`StartPayload`** · `packages/agent-factory/src/task/state.ts:40-55` · interface · ×2 files · ×4 uses

```ts
export interface StartPayload
```

<a id="interface-applyEntry"></a>

**`applyEntry`** · `packages/agent-factory/src/task/state.ts:309-312` · function · ×2 files · ×3 uses

```ts
export function applyEntry<K extends EntryType>(snapshot: Snapshot | undefined, customType: K, data: EntryData[K], at = new Date().toISOString()): Snapshot | undefined
```

<a id="interface-approvedFrom"></a>

**`approvedFrom`** · `packages/agent-factory/src/task/state.ts:402-404` · function · ×2 files · ×2 uses

```ts
export function approvedFrom(status: ReviewStatus, findings: Finding[]): boolean
```

`approved` is never the reviewer's own claim: it follows from the severities. Only a blocker or major finding rejects.

<a id="interface-conflictFeedback"></a>

**`conflictFeedback`** · `packages/agent-factory/src/task/state.ts:448-453` · function · ×2 files · ×4 uses

```ts
export function conflictFeedback(round: number, branch: string, files: string[], leftOpen: boolean, stack: string | null = null): string
```

The task branch does not rebase cleanly onto `branch`: the conflicting files and how to resolve them. `leftOpen`: a
rebase is still in progress in the task worktree, the coder finishes it.

<a id="interface-customDraft"></a>

**`customDraft`** · `packages/agent-factory/src/task/state.ts:374-376` · function · ×2 files · ×10 uses

```ts
export function customDraft<K extends EntryType>(customType: K, data: EntryData[K]): CustomEntry<K>
```

<a id="interface-isFactoryTurn"></a>

**`isFactoryTurn`** · `packages/agent-factory/src/task/state.ts:29` · constant · ×2 files · ×2 uses

```ts
export const isFactoryTurn
```

<a id="interface-minorFindings"></a>

**`minorFindings`** · `packages/agent-factory/src/task/state.ts:76-78` · function · ×2 files · ×2 uses

```ts
export function minorFindings(round: number, findings: readonly Finding[]): MinorFinding[]
```

<a id="interface-stateDraft"></a>

**`stateDraft`** · `packages/agent-factory/src/task/state.ts:378-380` · function · ×2 files · ×22 uses

```ts
export function stateDraft(state: State, round: number, reason: string): CustomEntry<"factory-state">
```

<a id="interface-CommitAskDraft"></a>

**`CommitAskDraft`** · `packages/agent-factory/src/task/state.ts:239-245` · interface · ×1 files · ×1 uses

```ts
export interface CommitAskDraft
```

<a id="interface-CustomEntry"></a>

**`CustomEntry`** · `packages/agent-factory/src/task/state.ts:223-227` · interface · ×1 files · ×2 uses

```ts
export interface CustomEntry<K extends EntryType>
```

<a id="interface-FEEDBACK_TYPE"></a>

**`FEEDBACK_TYPE`** · `packages/agent-factory/src/task/state.ts:194` · constant · ×1 files · ×2 uses

```ts
export const FEEDBACK_TYPE
```

<a id="interface-FeedbackDraft"></a>

**`FeedbackDraft`** · `packages/agent-factory/src/task/state.ts:231-237` · interface · ×1 files · ×2 uses

```ts
export interface FeedbackDraft
```

<a id="interface-MAX_MAP_ROUNDS"></a>

**`MAX_MAP_ROUNDS`** · `packages/agent-factory/src/task/state.ts:390` · constant · ×1 files · ×1 uses

```ts
export const MAX_MAP_ROUNDS
```

How many map rounds in a row a task gets; the next one blocks it.

<a id="interface-OUTPUT_TAIL_CHARS"></a>

**`OUTPUT_TAIL_CHARS`** · `packages/agent-factory/src/task/state.ts:200` · constant · ×1 files · ×1 uses

```ts
export const OUTPUT_TAIL_CHARS
```

<a id="interface-RETRY_PROMPT"></a>

**`RETRY_PROMPT`** · `packages/agent-factory/src/task/state.ts:198` · constant · ×1 files · ×1 uses

```ts
export const RETRY_PROMPT
```

The prompt of `/factory retry`.

<a id="interface-RoundData"></a>

**`RoundData`** · `packages/agent-factory/src/task/state.ts:68-71` · interface · ×1 files · ×2 uses

```ts
export interface RoundData
```

<a id="interface-closeSpan"></a>

**`closeSpan`** · `packages/agent-factory/src/task/state.ts:125-127` · function · ×1 files · ×4 uses

```ts
export function closeSpan<K extends string>(spent: Spent<K>, key: K, at: string): Spent<K>
```

Closes the open span at `at` and counts it for `key`.

<a id="interface-commandFeedback"></a>

**`commandFeedback`** · `packages/agent-factory/src/task/state.ts:415-420` · function · ×1 files · ×2 uses

```ts
export function commandFeedback(round: number, argv: string[], result: Pick<CommandResult, "exitCode" | "output">): string
```

A failed gate: its command, exit and the last lines of its output; the rerun, which books cores, shows the rest.

<a id="interface-conflictMarkersFeedback"></a>

**`conflictMarkersFeedback`** · `packages/agent-factory/src/task/state.ts:455-457` · function · ×1 files · ×1 uses

```ts
export function conflictMarkersFeedback(round: number, files: string[]): string
```

<a id="interface-feedbackDraft"></a>

**`feedbackDraft`** · `packages/agent-factory/src/task/state.ts:382-384` · function · ×1 files · ×1 uses

```ts
export function feedbackDraft(round: number, trigger: Trigger, content: string): FeedbackDraft
```

<a id="interface-followUpMessages"></a>

**`followUpMessages`** · `packages/agent-factory/src/task/state.ts:348-368` · function · ×1 files · ×1 uses

```ts
export function followUpMessages(entries: Iterable<{ type: string }>): string[]
```

The user's messages to the task of a session branch after its request, in order: the user `message` entries after
the `factory-task` entry but the first (the request `/factory start` sends), `/factory` commands and the prompts of
`/factory retry`. Feedback is a `custom_message` entry and never one of them. A thread task's log holds no user
`message` entries: its messages are the `factory-message` entries.

<a id="interface-isFactoryPrompt"></a>

**`isFactoryPrompt`** · `packages/agent-factory/src/task/state.ts:338-340` · function · ×1 files · ×2 uses

```ts
export function isFactoryPrompt(text: string): boolean
```

A user message the plugin sent itself: a `/factory` command or the prompt of `/factory retry`.

<a id="interface-mapGapsFeedback"></a>

**`mapGapsFeedback`** · `packages/agent-factory/src/task/state.ts:431-442` · function · ×1 files · ×2 uses

```ts
export function mapGapsFeedback(round: number, { headerless, staleOverviews, staleNotes }: MapGaps): string
```

The map gaps of the change (`mapGaps`): the files to give a header comment and the overviews and notes to confirm or replace.

<a id="interface-mergeFailedPrompt"></a>

**`mergeFailedPrompt`** · `packages/agent-factory/src/task/state.ts:326-328` · function · ×1 files · ×1 uses

```ts
export function mergeFailedPrompt(error: string): string
```

The prompt of `/factory retry` after a failed merge: no message the coder saw holds the merge's error.

<a id="interface-missingTestsFeedback"></a>

**`missingTestsFeedback`** · `packages/agent-factory/src/task/state.ts:426-428` · function · ×1 files · ×1 uses

```ts
export function missingTestsFeedback(round: number, files: string[]): string
```

<a id="interface-parseStartPayload"></a>

**`parseStartPayload`** · `packages/agent-factory/src/task/state.ts:477-482` · function · ×1 files · ×1 uses

```ts
export function parseStartPayload(text: string): StartPayload
```

The payload of `/factory start <json>`, which `launchTask` wrote from resolved settings. Throws on a wrong one.

<a id="interface-protectedFeedback"></a>

**`protectedFeedback`** · `packages/agent-factory/src/task/state.ts:422-424` · function · ×1 files · ×1 uses

```ts
export function protectedFeedback(round: number, paths: string[]): string
```

<a id="interface-rejectingLines"></a>

**`rejectingLines`** · `packages/agent-factory/src/task/state.ts:469-474` · function · ×1 files · ×1 uses

```ts
export function rejectingLines(findings: readonly Finding[]): string
```

The blocker and major findings, one line each.

<a id="interface-reviewFeedback"></a>

**`reviewFeedback`** · `packages/agent-factory/src/task/state.ts:463-466` · function · ×1 files · ×1 uses

```ts
export function reviewFeedback(round: number, findings: Finding[]): string
```

The next round's feedback: the blocker and major findings only, minor ones never reach the coder as a round. Each
finding is cut to its first line; `tasks.get` answers them whole (`review.findings`).

<a id="interface-roundsUsed"></a>

**`roundsUsed`** · `packages/agent-factory/src/task/state.ts:370-372` · function · ×1 files · ×1 uses

```ts
export function roundsUsed(snapshot: Snapshot): number
```

<a id="interface-spentUntil"></a>

**`spentUntil`** · `packages/agent-factory/src/task/state.ts:130-132` · function · ×1 files · ×1 uses

```ts
export function spentUntil(snapshot: Snapshot, interrupted: boolean, now: string): Spent<State | "gates">["ms"]
```

A task's wall time by state until `now`: the open span counts for its state, for `blocked` when its runner died, for none once final.

<a id="interface-EntryDraft"></a>

**`EntryDraft`** · `packages/agent-factory/src/task/state.ts:229` · type · ×0 files · ×0 uses

```ts
export type EntryDraft
```

<a id="interface-GatePhase"></a>

**`GatePhase`** · `packages/agent-factory/src/task/state.ts:31` · type · ×0 files · ×0 uses

```ts
export type GatePhase
```

<a id="interface-QuestionData"></a>

**`QuestionData`** · `packages/agent-factory/src/task/state.ts:105-110` · interface · ×0 files · ×0 uses

```ts
export interface QuestionData
```

What the coder asked the supervisor with `factory_ask_supervisor`.

<a id="interface-isEntryType"></a>

**`isEntryType`** · `packages/agent-factory/src/task/state.ts:305-307` · function · ×0 files · ×0 uses

```ts
export function isEntryType(value: string): value is EntryType
```
