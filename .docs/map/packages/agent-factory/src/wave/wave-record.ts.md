# `packages/agent-factory/src/wave/wave-record.ts`

Defines a wave's event log and how its current state is computed from it, with the rules of each stage.

A wave is a group of coding tasks sharing one branch, and what happens to it is recorded as appended events. This file says which events exist, folds them into the state the other wave modules read, and answers questions about the log such as what the orchestrator (the agent that plans the wave's tasks) has not been told yet. It does no reading or writing itself; the wave store keeps the log.

Consumes:
- The shared wave and task types that answers to clients use
- Gate step results as the task gates record them
- The task block reason for the output limit, which counts as a block the orchestrator rules on
- memory-store's changelog format for the text of a wave's entry

Provides:
- The event vocabulary of the wave log and the fold from it to a wave's state
- The stage table: which stages rest, are final, need attention, take no more tasks, or let a later wave start
- Which messages, contract changes, syncs and handoffs the orchestrator was not told yet
- Whether the orchestrator still rules on a block, or the supervisor does
- Whether a wave without tasks rests because its orchestrator's question is unanswered
- A wave's changelog entry: the orchestrator's text, else what its closing says the owner can do now, else the task titles

Invariants:
- Pure: no I/O and no process state
- A change to the fold or its shape must raise the fold version in wave-store.ts
- An event of an unknown kind throws; a new kind needs a case in the fold even when it changes nothing
- Once a wave's review began no task merge and no target sync may reach its branch until it builds or orchestrates again; the runner's own review and merge still move it when they bring the target in

Facts:
- Untold messages, contract changes and syncs are tracked by counts, so their order in the log must not change; handoffs are tracked by task key
- The orchestrator rules at most twice on one task's blocks and twice on the wave's own rejections and failed suites together; then the supervisor does
- A failed suite is told from a failed base proof only by the gate event directly before the blocked stage event: nothing may be logged between them
- Changing the goal clears the orchestration summary; changing what the wave waits for queues it again
- A wave blocked or cancelled while it built has not begun its review, so merges of its still running tasks land
- Dropping a task works only before it started, it then counts as cancelled; a repeated task key keeps its first declaration
- A contract event also adds that contract to the wave's own list
- Any stage event clears every task's launching mark, so a launch that failed or was stopped leaves its task pending again
- The factory's own fix, conflict and minors tasks do not count as tasks the wave was given

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central/central.ts`](../central/central.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)

## Imported by

- [`packages/agent-factory/scripts/migrate-task-starts.ts`](../../scripts/migrate-task-starts.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/central/central-test-kit.ts`](../central/central-test-kit.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](../pi/reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](../pi/task-detail-tui.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/owner-notes.ts`](../plan/owner-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](../plan/plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](../plan/work-graph.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/gates-prove-runner.ts`](gates-prove-runner.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](role-figures.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](wave-wait.ts.md)
- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](../workspace/runner-test-kit.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](../workspace/target-moved-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`waveFinal`](#interface-waveFinal) | constant | ×29 | ×53 |  | `packages/agent-factory/src/wave/wave-record.ts:70` |
| [`WaveFile`](#interface-WaveFile) | interface | ×27 | ×76 |  | `packages/agent-factory/src/wave/wave-record.ts:215-219` |
| [`WaveFold`](#interface-WaveFold) | interface | ×23 | ×150 | Everything of a `WaveView` that needs no task state, and the last stage event's `detail`. | `packages/agent-factory/src/wave/wave-record.ts:248-294` |
| [`NewWaveEvent`](#interface-NewWaveEvent) | type | ×12 | ×35 | An event to append; `at` defaults to now. | `packages/agent-factory/src/wave/wave-record.ts:213` |
| [`WaveEvent`](#interface-WaveEvent) | type | ×12 | ×36 | One line after the declaration. | `packages/agent-factory/src/wave/wave-record.ts:112-179` |
| [`WaveTaskReview`](#interface-WaveTaskReview) | type | ×5 | ×7 | One review of a task of a wave (`review-each.ts`): `key`/`taskId` the task, `round` the task's round judged, `tree` the… | `packages/agent-factory/src/wave/wave-record.ts:96` |
| [`waveCentral`](#interface-waveCentral) | constant | ×5 | ×8 | The wave's central branch as the shared code of `central/` takes it. | `packages/agent-factory/src/wave/wave-record.ts:297` |
| [`FoldedTask`](#interface-FoldedTask) | type | ×4 | ×12 | A wave's task as the log knows it: `started` and `sessionId` set by the `task` event that started it. `dropped`: never… | `packages/agent-factory/src/wave/wave-record.ts:225-245` |
| [`waveClosed`](#interface-waveClosed) | constant | ×4 | ×4 |  | `packages/agent-factory/src/wave/wave-record.ts:72` |
| [`waveTasksMerged`](#interface-waveTasksMerged) | constant | ×4 | ×5 | A wave whose tasks are all merged into its central branch: a wave after it may start on its change (`afterLook`). | `packages/agent-factory/src/wave/wave-record.ts:74` |
| [`EndedFold`](#interface-EndedFold) | type | ×3 | ×9 | An ended wave's fold with its kept record. | `packages/agent-factory/src/wave/wave-record.ts:311` |
| [`openOrchestratorQuestionIndex`](#interface-openOrchestratorQuestionIndex) | function | ×3 | ×3 | The index of the orchestrator's last own question that no `message` event follows; -1 when none. | `packages/agent-factory/src/wave/wave-record.ts:523-526` |
| [`orchestratorTurnAt`](#interface-orchestratorTurnAt) | function | ×3 | ×3 | The turn recorded by the wave's latest orchestrator launch at or before `at`; null: none, or one launched without a… | `packages/agent-factory/src/wave/wave-record.ts:495-499` |
| [`OrchestratorTurn`](#interface-OrchestratorTurn) | type | ×2 | ×2 | What an orchestrator turn works on, recorded at its launch: orchestrating, a ruling, a relay, the wave's changelog… | `packages/agent-factory/src/wave/wave-record.ts:492` |
| [`OwnerNote`](#interface-OwnerNote) | type | ×2 | ×2 | An entry of a wave's closing that the owner sees, uses or must decide. | `packages/agent-factory/src/wave/wave-record.ts:109` |
| [`OwnerNoteSection`](#interface-OwnerNoteSection) | type | ×2 | ×4 | The owner-notes section an orchestrator's entry marked `owner` goes to: owner_changes, deviations, limits, follow_ups… | `packages/agent-factory/src/wave/wave-record.ts:107` |
| [`WaveTaskEntry`](#interface-WaveTaskEntry) | type | ×2 | ×3 | A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,… | `packages/agent-factory/src/wave/wave-record.ts:27` |
| [`WaveTaskPass`](#interface-WaveTaskPass) | type | ×2 | ×4 | A passed `round` of a task without a review of its own: `tree` on `base` goes on to its merge as it is, and tasks stack… | `packages/agent-factory/src/wave/wave-record.ts:98` |
| [`awaitsOrchestratorAnswer`](#interface-awaitsOrchestratorAnswer) | function | ×2 | ×2 | Whether an orchestrating wave without a task waits on its orchestrator's open question (`waves.message` answers it):… | `packages/agent-factory/src/wave/wave-record.ts:541-543` |
| [`awaitsRuling`](#interface-awaitsRuling) | function | ×2 | ×2 | Whether the orchestrator of an orchestrated wave rules on the block of task `key` (null: the rejection) since `since`. | `packages/agent-factory/src/wave/wave-record.ts:185-188` |
| [`awaitsWaveRuling`](#interface-awaitsWaveRuling) | function | ×2 | ×2 | Whether an orchestrated wave still awaits its orchestrator's ruling on the wave: its rejection, or its own suites… | `packages/agent-factory/src/wave/wave-record.ts:196-204` |
| [`isBlockedByGates`](#interface-isBlockedByGates) | constant | ×2 | ×3 | Blocked by a failed gate proof of its base or a failed suite: a green target tip may cure it (`retryOnGreenTarget`). | `packages/agent-factory/src/wave/wave-record.ts:49` |
| [`isRoundsBlock`](#interface-isRoundsBlock) | function | ×2 | ×2 | A wave task's block its orchestrator rules on: its rounds used up (`max_rounds: &lt;gates or review>`) or stopped at the… | `packages/agent-factory/src/wave/wave-record.ts:207-209` |
| [`passedOnNoteIndex`](#interface-passedOnNoteIndex) | function | ×2 | ×2 | The index of the orchestrator's last note that passed on the question `task` asked at its state entry; -1 while none… | `packages/agent-factory/src/wave/wave-record.ts:532-535` |
| [`untoldContractChanges`](#interface-untoldContractChanges) | function | ×2 | ×3 | The contract changes no turn of the wave's orchestrator was told yet; never its own writes. | `packages/agent-factory/src/wave/wave-record.ts:546-552` |
| [`untoldMessages`](#interface-untoldMessages) | function | ×2 | ×3 | The supervisor's messages no turn of the orchestrator was told yet, each with the orchestrator's question it answers… | `packages/agent-factory/src/wave/wave-record.ts:502-514` |
| [`waveLanding`](#interface-waveLanding) | function | ×2 | ×2 | The changelog entry of a merged or merging wave: its orchestrator's text, else what its closing says the owner can do… | `packages/agent-factory/src/wave/wave-record.ts:475-482` |
| [`waveRests`](#interface-waveRests) | constant | ×2 | ×3 |  | `packages/agent-factory/src/wave/wave-record.ts:46` |
| [`DEFAULT_THINKING`](#interface-DEFAULT_THINKING) | constant | ×1 | ×1 | The level of a wave whose declaration names none. | `packages/agent-factory/src/wave/wave-record.ts:88` |
| [`WaveConflict`](#interface-WaveConflict) | type | ×1 | ×2 | Bringing the target in conflicted (`wave-review.ts`): the wave builds again with the task `key`, whose task worktree… | `packages/agent-factory/src/wave/wave-record.ts:104` |
| [`activeStages`](#interface-activeStages) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-record.ts:67-69` |
| [`applyWaveEvent`](#interface-applyWaveEvent) | function | ×1 | ×1 | Applies one event to `fold` in place. | `packages/agent-factory/src/wave/wave-record.ts:347-469` |
| [`givenTaskCount`](#interface-givenTaskCount) | function | ×1 | ×1 | How many tasks the wave was given: the factory's fix, conflict and minors tasks do not count. | `packages/agent-factory/src/wave/wave-record.ts:303-305` |
| [`hasClosingMinorsTask`](#interface-hasClosingMinorsTask) | constant | ×1 | ×3 | Whether the wave has its closing minors task: from then on its review runs its gates only and it merges. | `packages/agent-factory/src/wave/wave-record.ts:308` |
| [`initialFold`](#interface-initialFold) | function | ×1 | ×1 | A declared wave's state: `building` (`orchestrating` with a goal), `queued` with `after`. | `packages/agent-factory/src/wave/wave-record.ts:319-324` |
| [`isAnsweredAt`](#interface-isAnsweredAt) | constant | ×1 | ×1 | Whether a `message` event follows the event at `index`. | `packages/agent-factory/src/wave/wave-record.ts:520` |
| [`milestoneEnded`](#interface-milestoneEnded) | function | ×1 | ×1 | Whether a milestone with its waves at `stages` has ended: every one final and one merged (a milestone with nothing… | `packages/agent-factory/src/wave/wave-record.ts:82-84` |
| [`orchestratedGoal`](#interface-orchestratedGoal) | function | ×1 | ×1 | The goal the orchestrator's last finished turn was given, null before any. | `packages/agent-factory/src/wave/wave-record.ts:485-489` |
| [`tagPrefix`](#interface-tagPrefix) | function | ×1 | ×1 | A milestone's tag prefix: the tag up to and including its last `/`; a one-segment tag: "". | `packages/agent-factory/src/wave/wave-record.ts:77-79` |
| [`untoldHandoffs`](#interface-untoldHandoffs) | function | ×1 | ×1 | The handoffs of `tasks` no turn of the wave's orchestrator was told yet; never an absent one. | `packages/agent-factory/src/wave/wave-record.ts:564-567` |
| [`untoldSyncMessages`](#interface-untoldSyncMessages) | function | ×1 | ×2 | The `syncs` with a message (the wave's, oldest first) no turn of its orchestrator was told yet; a silent sync (null) is… | `packages/agent-factory/src/wave/wave-record.ts:555-558` |
| [`waveAttention`](#interface-waveAttention) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-record.ts:71` |
| [`waveSpentUntil`](#interface-waveSpentUntil) | function | ×1 | ×1 | The wave's wall time by stage until `now`: the open span counts for its stage, for `blocked` when its runner died, for… | `packages/agent-factory/src/wave/wave-record.ts:314-316` |
| [`StageFacts`](#interface-StageFacts) | type | ×0 | ×0 | What the active stages are judged on: the stored stage, its tasks' states, whether its scouts and its orchestrator work… | `packages/agent-factory/src/wave/wave-record.ts:52` |
| [`TaskHandoff`](#interface-TaskHandoff) | type | ×0 | ×0 | A wave task's handoff (contract coder-handoffs): null when its report holds none and it is not `done`, or it is… | `packages/agent-factory/src/wave/wave-record.ts:561` |
| [`WaveMinorsTask`](#interface-WaveMinorsTask) | type | ×0 | ×0 | A minors task of the wave: its key, the ids of the plan's points it was given, whether it is the wave's closing one. | `packages/agent-factory/src/wave/wave-record.ts:300` |

<a id="interface-waveFinal"></a>

**`waveFinal`** · `packages/agent-factory/src/wave/wave-record.ts:70` · constant · ×29 files · ×53 uses

```ts
export const waveFinal
```

<a id="interface-WaveFile"></a>

**`WaveFile`** · `packages/agent-factory/src/wave/wave-record.ts:215-219` · interface · ×27 files · ×76 uses

```ts
export interface WaveFile
```

<a id="interface-WaveFold"></a>

**`WaveFold`** · `packages/agent-factory/src/wave/wave-record.ts:248-294` · interface · ×23 files · ×150 uses

```ts
export interface WaveFold extends WaveDeclaration
```

Everything of a `WaveView` that needs no task state, and the last stage event's `detail`.

<a id="interface-NewWaveEvent"></a>

**`NewWaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:213` · type · ×12 files · ×35 uses

```ts
export type NewWaveEvent
```

An event to append; `at` defaults to now.

<a id="interface-WaveEvent"></a>

**`WaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:112-179` · type · ×12 files · ×36 uses

```ts
export type WaveEvent
```

One line after the declaration.

<a id="interface-WaveTaskReview"></a>

**`WaveTaskReview`** · `packages/agent-factory/src/wave/wave-record.ts:96` · type · ×5 files · ×7 uses

```ts
export type WaveTaskReview
```

One review of a task of a wave (`review-each.ts`): `key`/`taskId` the task, `round` the task's round
judged, `tree` the task worktree's tree it judged on `base` (the next review's diff starts there while the base stays),
`contracts` the hash of the contracts' text in its prompt (null: none), `change` the patch id of `tree` against
`base`: a later round with the same change takes an approval over unreviewed. `error`: why a failed run failed.

<a id="interface-waveCentral"></a>

**`waveCentral`** · `packages/agent-factory/src/wave/wave-record.ts:297` · constant · ×5 files · ×8 uses

```ts
export const waveCentral
```

The wave's central branch as the shared code of `central/` takes it.

<a id="interface-FoldedTask"></a>

**`FoldedTask`** · `packages/agent-factory/src/wave/wave-record.ts:225-245` · type · ×4 files · ×12 uses

```ts
export type FoldedTask
```

A wave's task as the log knows it: `started` and `sessionId` set by the `task` event that started it. `dropped`: never
started, and a later `tasks` event dropped it (it could never start, or `tasks.cancel` cancelled it pending); it counts as cancelled.

<a id="interface-waveClosed"></a>

**`waveClosed`** · `packages/agent-factory/src/wave/wave-record.ts:72` · constant · ×4 files · ×4 uses

```ts
export const waveClosed
```

<a id="interface-waveTasksMerged"></a>

**`waveTasksMerged`** · `packages/agent-factory/src/wave/wave-record.ts:74` · constant · ×4 files · ×5 uses

```ts
export const waveTasksMerged
```

A wave whose tasks are all merged into its central branch: a wave after it may start on its change (`afterLook`).

<a id="interface-EndedFold"></a>

**`EndedFold`** · `packages/agent-factory/src/wave/wave-record.ts:311` · type · ×3 files · ×9 uses

```ts
export type EndedFold
```

An ended wave's fold with its kept record.

<a id="interface-openOrchestratorQuestionIndex"></a>

**`openOrchestratorQuestionIndex`** · `packages/agent-factory/src/wave/wave-record.ts:523-526` · function · ×3 files · ×3 uses

```ts
export function openOrchestratorQuestionIndex(events: readonly { kind: string }[]): number
```

The index of the orchestrator's last own question that no `message` event follows; -1 when none.

<a id="interface-orchestratorTurnAt"></a>

**`orchestratorTurnAt`** · `packages/agent-factory/src/wave/wave-record.ts:495-499` · function · ×3 files · ×3 uses

```ts
export function orchestratorTurnAt(events: readonly WaveEvent[], at: string): OrchestratorTurn | null
```

The turn recorded by the wave's latest orchestrator launch at or before `at`; null: none, or one launched without a turn.

<a id="interface-OrchestratorTurn"></a>

**`OrchestratorTurn`** · `packages/agent-factory/src/wave/wave-record.ts:492` · type · ×2 files · ×2 uses

```ts
export type OrchestratorTurn
```

What an orchestrator turn works on, recorded at its launch: orchestrating, a ruling, a relay, the wave's changelog entry, or a coder's question (`task`: its key).

<a id="interface-OwnerNote"></a>

**`OwnerNote`** · `packages/agent-factory/src/wave/wave-record.ts:109` · type · ×2 files · ×2 uses

```ts
export type OwnerNote
```

An entry of a wave's closing that the owner sees, uses or must decide.

<a id="interface-OwnerNoteSection"></a>

**`OwnerNoteSection`** · `packages/agent-factory/src/wave/wave-record.ts:107` · type · ×2 files · ×4 uses

```ts
export type OwnerNoteSection
```

The owner-notes section an orchestrator's entry marked `owner` goes to: owner_changes, deviations, limits, follow_ups in turn.

<a id="interface-WaveTaskEntry"></a>

**`WaveTaskEntry`** · `packages/agent-factory/src/wave/wave-record.ts:27` · type · ×2 files · ×3 uses

```ts
export type WaveTaskEntry
```

A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,
`[A-Za-z0-9._-]+`; `after` = keys of the same wave; `model`: which tier this task's coder runs on, absent: the last
of the wave's `roles.coder`, resolved against the wave's stored settings when the task starts. `id`: the task's id,
given when it is declared and taken by its launch. `review`: the wave's reviewer judges this task before it merges;
absent: only the wave's final review sees its change.

<a id="interface-WaveTaskPass"></a>

**`WaveTaskPass`** · `packages/agent-factory/src/wave/wave-record.ts:98` · type · ×2 files · ×4 uses

```ts
export type WaveTaskPass
```

A passed `round` of a task without a review of its own: `tree` on `base` goes on to its merge as it is, and tasks stack on it.

<a id="interface-awaitsOrchestratorAnswer"></a>

**`awaitsOrchestratorAnswer`** · `packages/agent-factory/src/wave/wave-record.ts:541-543` · function · ×2 files · ×2 uses

```ts
export function awaitsOrchestratorAnswer(fold: Pick<WaveFold, "stage" | "tasks">, events: readonly WaveEvent[]): boolean
```

Whether an orchestrating wave without a task waits on its orchestrator's open question (`waves.message` answers it):
its runner takes no turn and rests, and the wave is not interrupted.

<a id="interface-awaitsRuling"></a>

**`awaitsRuling`** · `packages/agent-factory/src/wave/wave-record.ts:185-188` · function · ×2 files · ×2 uses

```ts
export function awaitsRuling(events: readonly WaveEvent[], key: string | null, since: string): boolean
```

Whether the orchestrator of an orchestrated wave rules on the block of task `key` (null: the rejection) since `since`.

<a id="interface-awaitsWaveRuling"></a>

**`awaitsWaveRuling`** · `packages/agent-factory/src/wave/wave-record.ts:196-204` · function · ×2 files · ×2 uses

```ts
export function awaitsWaveRuling(stage: WaveStage, isOrchestrated: boolean, events: readonly WaveEvent[]): boolean
```

Whether an orchestrated wave still awaits its orchestrator's ruling on the wave: its rejection, or its own suites
failing (blocked `gates` right after a failed `gate` event). A failed gate proof blocks `building` with no `gate`
event before its stage event and stays the supervisor's, as does `infra`.

<a id="interface-isBlockedByGates"></a>

**`isBlockedByGates`** · `packages/agent-factory/src/wave/wave-record.ts:49` · constant · ×2 files · ×3 uses

```ts
export const isBlockedByGates
```

Blocked by a failed gate proof of its base or a failed suite: a green target tip may cure it (`retryOnGreenTarget`).

<a id="interface-isRoundsBlock"></a>

**`isRoundsBlock`** · `packages/agent-factory/src/wave/wave-record.ts:207-209` · function · ×2 files · ×2 uses

```ts
export function isRoundsBlock(task: { state: State | null; reason: string | null; running: boolean; interrupted: boolean }): boolean
```

A wave task's block its orchestrator rules on: its rounds used up (`max_rounds: <gates or review>`) or stopped at the output limit (`output limit`), its runner gone.

<a id="interface-passedOnNoteIndex"></a>

**`passedOnNoteIndex`** · `packages/agent-factory/src/wave/wave-record.ts:532-535` · function · ×2 files · ×2 uses

```ts
export function passedOnNoteIndex(task: { id: string; at: string | null }, events: readonly WaveEvent[]): number
```

The index of the orchestrator's last note that passed on the question `task` asked at its state entry; -1 while none
did (an older note passed on an earlier question).

<a id="interface-untoldContractChanges"></a>

**`untoldContractChanges`** · `packages/agent-factory/src/wave/wave-record.ts:546-552` · function · ×2 files · ×3 uses

```ts
export function untoldContractChanges(events: readonly WaveEvent[], waveId: string): Extract<WaveEvent, { kind: "contract" }>[]
```

The contract changes no turn of the wave's orchestrator was told yet; never its own writes.

<a id="interface-untoldMessages"></a>

**`untoldMessages`** · `packages/agent-factory/src/wave/wave-record.ts:502-514` · function · ×2 files · ×3 uses

```ts
export function untoldMessages(events: readonly WaveEvent[]): { at: string; text: string; question: string | null }[]
```

The supervisor's messages no turn of the orchestrator was told yet, each with the orchestrator's question it answers (null: none).

<a id="interface-waveLanding"></a>

**`waveLanding`** · `packages/agent-factory/src/wave/wave-record.ts:475-482` · function · ×2 files · ×2 uses

```ts
export function waveLanding({ declaration, fold, events }: WaveFile): Landing
```

The changelog entry of a merged or merging wave: its orchestrator's text, else what its closing says the owner can do
now, else its tasks' titles.

<a id="interface-waveRests"></a>

**`waveRests`** · `packages/agent-factory/src/wave/wave-record.ts:46` · constant · ×2 files · ×3 uses

```ts
export const waveRests
```

<a id="interface-DEFAULT_THINKING"></a>

**`DEFAULT_THINKING`** · `packages/agent-factory/src/wave/wave-record.ts:88` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_THINKING: ThinkingLevel
```

The level of a wave whose declaration names none.

<a id="interface-WaveConflict"></a>

**`WaveConflict`** · `packages/agent-factory/src/wave/wave-record.ts:104` · type · ×1 files · ×2 uses

```ts
export type WaveConflict
```

Bringing the target in conflicted (`wave-review.ts`): the wave builds again with the task `key`,
whose task worktree holds the wave's central branch `head` merged onto the target's tip `onto` with the markers left
(`wave-fixes.ts`). `files`: the conflicting paths.

<a id="interface-activeStages"></a>

**`activeStages`** · `packages/agent-factory/src/wave/wave-record.ts:67-69` · function · ×1 files · ×1 uses

```ts
export function activeStages(facts: StageFacts): string[]
```

<a id="interface-applyWaveEvent"></a>

**`applyWaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:347-469` · function · ×1 files · ×1 uses

```ts
export function applyWaveEvent(fold: WaveFold, declaration: WaveDeclaration, event: WaveEvent): void
```

Applies one event to `fold` in place.

<a id="interface-givenTaskCount"></a>

**`givenTaskCount`** · `packages/agent-factory/src/wave/wave-record.ts:303-305` · function · ×1 files · ×1 uses

```ts
export function givenTaskCount(fold: Pick<WaveFold, "tasks" | "fixes" | "conflicts" | "minorsTasks">): number
```

How many tasks the wave was given: the factory's fix, conflict and minors tasks do not count.

<a id="interface-hasClosingMinorsTask"></a>

**`hasClosingMinorsTask`** · `packages/agent-factory/src/wave/wave-record.ts:308` · constant · ×1 files · ×3 uses

```ts
export const hasClosingMinorsTask
```

Whether the wave has its closing minors task: from then on its review runs its gates only and it merges.

<a id="interface-initialFold"></a>

**`initialFold`** · `packages/agent-factory/src/wave/wave-record.ts:319-324` · function · ×1 files · ×1 uses

```ts
export function initialFold(declaration: WaveDeclaration): WaveFold
```

A declared wave's state: `building` (`orchestrating` with a goal), `queued` with `after`.

<a id="interface-isAnsweredAt"></a>

**`isAnsweredAt`** · `packages/agent-factory/src/wave/wave-record.ts:520` · constant · ×1 files · ×1 uses

```ts
export const isAnsweredAt
```

Whether a `message` event follows the event at `index`.

<a id="interface-milestoneEnded"></a>

**`milestoneEnded`** · `packages/agent-factory/src/wave/wave-record.ts:82-84` · function · ×1 files · ×1 uses

```ts
export function milestoneEnded(stages: readonly WaveStage[]): boolean
```

Whether a milestone with its waves at `stages` has ended: every one final and one merged (a milestone with nothing merged was given up).

<a id="interface-orchestratedGoal"></a>

**`orchestratedGoal`** · `packages/agent-factory/src/wave/wave-record.ts:485-489` · function · ×1 files · ×1 uses

```ts
export function orchestratedGoal(file: Pick<WaveFile, "declaration" | "events">): string | null
```

The goal the orchestrator's last finished turn was given, null before any.

<a id="interface-tagPrefix"></a>

**`tagPrefix`** · `packages/agent-factory/src/wave/wave-record.ts:77-79` · function · ×1 files · ×1 uses

```ts
export function tagPrefix(tag: string): string
```

A milestone's tag prefix: the tag up to and including its last `/`; a one-segment tag: "".

<a id="interface-untoldHandoffs"></a>

**`untoldHandoffs`** · `packages/agent-factory/src/wave/wave-record.ts:564-567` · function · ×1 files · ×1 uses

```ts
export function untoldHandoffs(events: readonly WaveEvent[], tasks: readonly TaskHandoff[]): (TaskHandoff & { handoff: string })[]
```

The handoffs of `tasks` no turn of the wave's orchestrator was told yet; never an absent one.

<a id="interface-untoldSyncMessages"></a>

**`untoldSyncMessages`** · `packages/agent-factory/src/wave/wave-record.ts:555-558` · function · ×1 files · ×2 uses

```ts
export function untoldSyncMessages(events: readonly WaveEvent[], syncs: readonly { at: string; message: string | null }[]): { at: string; message: string }[]
```

The `syncs` with a message (the wave's, oldest first) no turn of its orchestrator was told yet; a silent sync (null) is never told.

<a id="interface-waveAttention"></a>

**`waveAttention`** · `packages/agent-factory/src/wave/wave-record.ts:71` · constant · ×1 files · ×1 uses

```ts
export const waveAttention
```

<a id="interface-waveSpentUntil"></a>

**`waveSpentUntil`** · `packages/agent-factory/src/wave/wave-record.ts:314-316` · function · ×1 files · ×1 uses

```ts
export function waveSpentUntil(fold: WaveFold, interrupted: boolean, now: string): Spent<WaveStage>["ms"]
```

The wave's wall time by stage until `now`: the open span counts for its stage, for `blocked` when its runner died, for none once final.

<a id="interface-StageFacts"></a>

**`StageFacts`** · `packages/agent-factory/src/wave/wave-record.ts:52` · type · ×0 files · ×0 uses

```ts
export type StageFacts
```

What the active stages are judged on: the stored stage, its tasks' states, whether its scouts and its orchestrator work for it.

<a id="interface-TaskHandoff"></a>

**`TaskHandoff`** · `packages/agent-factory/src/wave/wave-record.ts:561` · type · ×0 files · ×0 uses

```ts
export type TaskHandoff
```

A wave task's handoff (contract coder-handoffs): null when its report holds none and it is not `done`, or it is cancelled or not started.

<a id="interface-WaveMinorsTask"></a>

**`WaveMinorsTask`** · `packages/agent-factory/src/wave/wave-record.ts:300` · type · ×0 files · ×0 uses

```ts
export type WaveMinorsTask
```

A minors task of the wave: its key, the ids of the plan's points it was given, whether it is the wave's closing one.
