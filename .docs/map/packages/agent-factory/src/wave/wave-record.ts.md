# `packages/agent-factory/src/wave/wave-record.ts`

Defines a wave's event log and how its current state is computed from it, with the rules of each stage.

A wave is a group of coding tasks sharing one branch, and what happens to it is recorded as appended events. This file says which events exist, folds them into the state the other wave modules read, and answers questions about the log such as what the orchestrator (the agent that plans the wave's tasks) has not been told yet. It does no reading or writing itself; the wave store keeps the log.

Consumes:
- The shared wave and task types that answers to clients use
- Gate step results as the task gates record them
- The task block reason for the output limit, which counts as a block the orchestrator rules on
- memory-store's changelog format for the text of a wave's entry
- The task's reading of recorded review findings and severity counts, which brings those of earlier releases into today's form
- The landing rules of `central-worktree/` for a wave's branch

Provides:
- The event vocabulary of the wave log and the fold from it to a wave's state, its task and final reviews included, each with the fixer's answers, what the reviewer said of earlier findings and the orchestrator's rulings
- The stage table: which stages rest, are final, need attention, take no more tasks or have all tasks merged
- The reduced form of an ended wave (a few fields of its declaration and fold) that readers of a plan's waves get, and the reduction to it, which leaves an open wave whole
- How long a wave with its tasks done was held back before its merge: the sum of closed holds and the start of an open one
- Which contract changes, syncs, handoffs and reports of repeated tests the orchestrator was not told yet, and whether it is still to be told of a standstill
- The wording of the stage detail for a wait on the gate proof, and the test that recognises it
- Whether the orchestrator still rules on a block, or the supervisor does
- A wave's changelog entry: the orchestrator's text, else what its closing says the owner can do now, else the task titles
- The title of that entry: for a wave with a goal the orchestrator's commit title when it gave one, else the wave's title
- The commit message the wave's orchestrator gave last, null without one
- A wave's central branch in the form the shared code of `central-worktree/` takes, with no sources: a plan's wave lands as a merge commit, a wave without a plan with a clean history

Invariants:
- Pure: no I/O and no process state
- A change to the fold or its shape must raise the fold version in wave-store.ts
- A change to the reduced form of an ended wave or to the reduction must raise the ended wave version in wave-store.ts, else kept lines keep the old form
- An event of an unknown kind throws; a new kind needs a case in the fold even when it changes nothing
- Once a wave's review began, task merges and target syncs stay off its branch until it builds or orchestrates again

Facts:
- A `finding_ruling` event is folded onto the last review of its round, of its task or with no key of the wave; empty rulings still mark the review as ruled on
- A `finding_ruling` is not a `ruling` event, so it does not count against the orchestrator's limit of rulings on blocks
- The wording of the gate proof wait detail must stay: it is the only trace of that wait in a log, and the standstill figure reads it from past waves
- A standstill is a cause on a `building` stage event and not part of the fold; the orchestrator counts as told by a `told` event naming its `since`, or by a ruling on one of its tasks since then
- A merge hold opens at a `building` stage event marked built, or one without the mark whose detail begins as earlier releases told the hold; a repeated one, or a `building` event with another detail, leaves it open
- A merge hold closes at a stage event of another stage, a tasks event that adds a task, or an update of what the wave waits for
- Whether the orchestrator's own question is open is decided in wave-questions.ts
- Untold contract changes and syncs are tracked by counts, so their order in the log must not change; handoffs are tracked by task key, reports of repeated tests by the report's key
- A sync record without the conflict flag, as an older release wrote it, counts as having a predicted conflict
- The orchestrator rules at most twice on one task's blocks and twice on the wave's own rejections and failed suites together; then the supervisor does
- A failed suite is told from a failed base proof only by the gate event directly before the blocked stage event: nothing may be logged between them
- Changing the goal clears the orchestration summary, and an `orchestrated` event of another goal does not set it
- Changing what the wave waits for queues it again and drops its conflicts and their tasks, also from other tasks' `after`
- A wave blocked or cancelled while it built has not begun its review, so merges of its still running tasks land
- Dropping a task works only before it started, it then counts as cancelled; a repeated task key keeps its first declaration
- A contract event also adds that contract to the wave's own list
- Any stage event clears every task's launching mark, so a launch that failed or was stopped leaves its task pending again
- The factory's own fix, conflict and minors tasks do not count as tasks the wave was given
- The built mark is set by a stage event that says so or by the stage merged, and no later event clears it; the stage reviewing alone does not count, since a runner of an earlier release gets there without the mark and lands its wave squashed
- A `conflict` event without `from` is in logs of finished waves of earlier releases and means the target
- A wave is queued at its declaration when it names waves to come after or is declared as queued; the latter mark is left out of the fold, so an empty `after` does not say that the wave waits for nothing
- `message` events, and the `message` and `delivered` fields of updates, are in logs from before the message pools: they are folded, and no turn or notice is given them
- A `told` event's `count` of `message` events is written as 0 and kept because other releases sum it up
- A final review's contracts hash leaves out the wave's own `decisions`; without the hash the review was recorded by an earlier release, and null means the wave had no contracts
- The last `changelog` event counts for the changelog entry and the user summary, while the commit message comes from the last one that holds a message, so a later failed question keeps it; none of the three is part of the fold
- A `kept` event's reviewer finding counts are folded under today's severities

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/pool/test-streaks.ts`](../pool/test-streaks.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)

## Imported by

- [`factory/preview_sample_plan.ts`](../../../../factory/preview_sample_plan.ts.md)
- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](../plan/coder-kind.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](../plan/graph.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](../plan/link-changes.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](../plan/message-kinds.ts.md)
- [`packages/agent-factory/src/plan/owner-notes.ts`](../plan/owner-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](../plan/plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-notes.ts`](../plan/plan-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](../plan/plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](../plan/work-graph.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/figures-export.ts`](../stats/figures-export.ts.md)
- [`packages/agent-factory/src/stats/insights-standstills.ts`](../stats/insights-standstills.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/stats/reviews-export.ts`](../stats/reviews-export.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](coder-seat.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](finding-rulings.ts.md)
- [`packages/agent-factory/src/wave/gates-prove-runner.ts`](gates-prove-runner.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](orchestration-closing.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](role-figures.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](wave-questions.ts.md)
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
| [`WaveFold`](#interface-WaveFold) | interface | ×38 | ×220 | Everything of a `WaveView` that needs no task state, and the last stage event's `detail`. | `packages/agent-factory/src/wave/wave-record.ts:349-405` |
| [`WaveFile`](#interface-WaveFile) | interface | ×32 | ×91 |  | `packages/agent-factory/src/wave/wave-record.ts:316-318` |
| [`waveFinal`](#interface-waveFinal) | constant | ×32 | ×68 |  | `packages/agent-factory/src/wave/wave-record.ts:78` |
| [`WaveEvent`](#interface-WaveEvent) | type | ×16 | ×69 | One line after the declaration. | `packages/agent-factory/src/wave/wave-record.ts:135-225` |
| [`NewWaveEvent`](#interface-NewWaveEvent) | type | ×14 | ×39 | An event to append; `at` defaults to now. | `packages/agent-factory/src/wave/wave-record.ts:280` |
| [`WaveDigest`](#interface-WaveDigest) | interface | ×9 | ×50 | What the readers of a plan's waves need of each: an open wave has its whole fold too (`isOpenWave`), an ended one only… | `packages/agent-factory/src/wave/wave-record.ts:289-297` |
| [`WaveFinalReview`](#interface-WaveFinalReview) | type | ×8 | ×16 | One final review of the wave. `contracts`: the hash of the contracts it was given under, without the wave's own… | `packages/agent-factory/src/wave/wave-record.ts:119` |
| [`WaveTaskReview`](#interface-WaveTaskReview) | type | ×7 | ×14 | One review of a task of a wave (`review-each.ts`): `key`/`taskId` the task, `round` the task's round judged, `tree` the… | `packages/agent-factory/src/wave/wave-record.ts:113` |
| [`FoldedTask`](#interface-FoldedTask) | type | ×6 | ×15 | A wave's task as the log knows it: `started` and `sessionId` set by the `task` event that started it. `dropped`: never… | `packages/agent-factory/src/wave/wave-record.ts:324-346` |
| [`isOpenWave`](#interface-isOpenWave) | constant | ×6 | ×9 |  | `packages/agent-factory/src/wave/wave-record.ts:299` |
| [`EndedFold`](#interface-EndedFold) | type | ×5 | ×13 | An ended wave's fold with its kept record. | `packages/agent-factory/src/wave/wave-record.ts:422` |
| [`JudgedReview`](#interface-JudgedReview) | type | ×5 | ×13 | A review as the fold holds it. `findings`: all open after it, those carried over from the review before included.… | `packages/agent-factory/src/wave/wave-record.ts:104` |
| [`waveCentral`](#interface-waveCentral) | constant | ×5 | ×8 | The wave's central branch as the shared code of `central-worktree/` takes it. | `packages/agent-factory/src/wave/wave-record.ts:408` |
| [`FoldedWave`](#interface-FoldedWave) | interface | ×4 | ×11 | A wave as its kept fold tells it, its events not read. | `packages/agent-factory/src/wave/wave-record.ts:283-286` |
| [`WaveConflict`](#interface-WaveConflict) | type | ×3 | ×7 | Bringing the target or a source (`from`) in conflicted: the task `key` resolves it, whose worktree holds the wave's… | `packages/agent-factory/src/wave/wave-record.ts:127` |
| [`WaveTaskEntry`](#interface-WaveTaskEntry) | type | ×3 | ×4 | A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,… | `packages/agent-factory/src/wave/wave-record.ts:35` |
| [`awaitsWaveRuling`](#interface-awaitsWaveRuling) | function | ×3 | ×3 | Whether an orchestrated wave still awaits its orchestrator's ruling on the wave: its rejection, or its own suites… | `packages/agent-factory/src/wave/wave-record.ts:263-271` |
| [`givenTaskCount`](#interface-givenTaskCount) | function | ×3 | ×3 | How many tasks the wave was given: the factory's fix, conflict and minors tasks do not count. | `packages/agent-factory/src/wave/wave-record.ts:414-416` |
| [`orchestratorTurnAt`](#interface-orchestratorTurnAt) | function | ×3 | ×3 | The turn recorded by the wave's latest orchestrator launch at or before `at`; null: none, or one launched without a… | `packages/agent-factory/src/wave/wave-record.ts:655-659` |
| [`waveClosed`](#interface-waveClosed) | constant | ×3 | ×3 |  | `packages/agent-factory/src/wave/wave-record.ts:80` |
| [`OrchestratorTurn`](#interface-OrchestratorTurn) | type | ×2 | ×2 | What an orchestrator turn works on, recorded at its launch: orchestrating, a ruling, a relay, the wave's changelog… | `packages/agent-factory/src/wave/wave-record.ts:652` |
| [`OwnerNote`](#interface-OwnerNote) | type | ×2 | ×2 | An entry of a wave's closing that the owner sees, uses or must decide. | `packages/agent-factory/src/wave/wave-record.ts:132` |
| [`OwnerNoteSection`](#interface-OwnerNoteSection) | type | ×2 | ×4 | The owner-notes section an orchestrator's entry marked `owner` goes to: owner_changes, deviations, limits, follow_ups… | `packages/agent-factory/src/wave/wave-record.ts:130` |
| [`WaveTaskPass`](#interface-WaveTaskPass) | type | ×2 | ×4 | A passed `round` of a task without a review of its own: `tree` on `base` goes on to its merge as it is, and tasks stack… | `packages/agent-factory/src/wave/wave-record.ts:121` |
| [`applyWaveEvent`](#interface-applyWaveEvent) | function | ×2 | ×2 | Applies one event to `fold` in place. | `packages/agent-factory/src/wave/wave-record.ts:481-616` |
| [`awaitsRuling`](#interface-awaitsRuling) | function | ×2 | ×2 | Whether the orchestrator of an orchestrated wave rules on the block of task `key` (null: the rejection) since `since`. | `packages/agent-factory/src/wave/wave-record.ts:239-242` |
| [`awaitsStandstillTurn`](#interface-awaitsStandstillTurn) | function | ×2 | ×3 | Whether the wave's orchestrator is still to be told of `standstill`; false for a wave without an orchestrator. A ruling… | `packages/agent-factory/src/wave/wave-record.ts:248-255` |
| [`initialFold`](#interface-initialFold) | function | ×2 | ×2 | A declared wave's state: `building` (`orchestrating` with a goal), `queued` with `after` or `isQueued`. | `packages/agent-factory/src/wave/wave-record.ts:430-437` |
| [`isBlockedByGates`](#interface-isBlockedByGates) | constant | ×2 | ×3 | Blocked by a failed gate proof of its base or a failed suite: a green target tip may cure it (`retryOnGreenTarget`). | `packages/agent-factory/src/wave/wave-record.ts:57` |
| [`isRoundsBlock`](#interface-isRoundsBlock) | function | ×2 | ×2 | A wave task's block its orchestrator rules on: its rounds used up (`max_rounds: &lt;gates or review>`) or stopped at the… | `packages/agent-factory/src/wave/wave-record.ts:274-276` |
| [`passedOnNoteIndex`](#interface-passedOnNoteIndex) | function | ×2 | ×2 | The index of the last note that left the question `task` waits on since its state entry to the supervisor; -1 while… | `packages/agent-factory/src/wave/wave-record.ts:665-668` |
| [`untoldContractChanges`](#interface-untoldContractChanges) | function | ×2 | ×3 | The contract changes no turn of the wave's orchestrator was told yet; never its own writes. | `packages/agent-factory/src/wave/wave-record.ts:671-677` |
| [`waveLanding`](#interface-waveLanding) | function | ×2 | ×3 | The changelog entry of a merged or merging wave: its orchestrator's text, else what its closing says the owner can do… | `packages/agent-factory/src/wave/wave-record.ts:622-631` |
| [`waveRests`](#interface-waveRests) | constant | ×2 | ×3 |  | `packages/agent-factory/src/wave/wave-record.ts:54` |
| [`DEFAULT_THINKING`](#interface-DEFAULT_THINKING) | constant | ×1 | ×1 | The level of a wave whose declaration names none. | `packages/agent-factory/src/wave/wave-record.ts:96` |
| [`activeStages`](#interface-activeStages) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-record.ts:75-77` |
| [`gateProofWaitDetail`](#interface-gateProofWaitDetail) | constant | ×1 | ×1 | The `detail` of a `building` stage event whose tasks wait for the gate proof `proof` of `target`. | `packages/agent-factory/src/wave/wave-record.ts:231` |
| [`hasClosingMinorsTask`](#interface-hasClosingMinorsTask) | constant | ×1 | ×3 | Whether the wave has its closing minors task: from then on its review runs its gates only and it merges. | `packages/agent-factory/src/wave/wave-record.ts:419` |
| [`isGateProofWaitDetail`](#interface-isGateProofWaitDetail) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-record.ts:233` |
| [`isPlanComplete`](#interface-isPlanComplete) | function | ×1 | ×1 | Whether the orchestrator's last closing says the wave needs no further task as far as it knows; false before any. | `packages/agent-factory/src/wave/wave-record.ts:646-649` |
| [`landingCommitOf`](#interface-landingCommitOf) | function | ×1 | ×1 | The last commit message the wave's orchestrator gave, also when a later question for one failed; null without any. | `packages/agent-factory/src/wave/wave-record.ts:634-636` |
| [`milestoneEnded`](#interface-milestoneEnded) | function | ×1 | ×1 | Whether a milestone with its waves at `stages` has ended: every one final and one merged (a milestone with nothing… | `packages/agent-factory/src/wave/wave-record.ts:90-92` |
| [`orchestratedGoal`](#interface-orchestratedGoal) | function | ×1 | ×1 | The goal the orchestrator's last finished turn was given, null before any. | `packages/agent-factory/src/wave/wave-record.ts:639-643` |
| [`tagPrefix`](#interface-tagPrefix) | function | ×1 | ×1 | A milestone's tag prefix: the tag up to and including its last `/`; a one-segment tag: "". | `packages/agent-factory/src/wave/wave-record.ts:85-87` |
| [`untoldHandoffs`](#interface-untoldHandoffs) | function | ×1 | ×2 | The handoffs of `tasks` no turn of the wave's orchestrator was told yet; never an absent one. | `packages/agent-factory/src/wave/wave-record.ts:692-695` |
| [`untoldStuckTests`](#interface-untoldStuckTests) | function | ×1 | ×1 | The reports of `stuck` no turn of the wave's orchestrator was told yet. | `packages/agent-factory/src/wave/wave-record.ts:698-701` |
| [`untoldSyncMessages`](#interface-untoldSyncMessages) | function | ×1 | ×2 | The `syncs` with a message (the wave's, oldest first) no turn of its orchestrator was told yet; a silent sync (null) is… | `packages/agent-factory/src/wave/wave-record.ts:680-683` |
| [`waveAttention`](#interface-waveAttention) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-record.ts:79` |
| [`waveDigest`](#interface-waveDigest) | function | ×1 | ×1 | An ended wave reduced to a `WaveDigest`; a change of it raises `ENDED_WAVE_VERSION` in `wave-store.ts`. | `packages/agent-factory/src/wave/wave-record.ts:302-314` |
| [`waveSpentUntil`](#interface-waveSpentUntil) | function | ×1 | ×1 | The wave's wall time by stage until `now`: the open span counts for its stage, for `blocked` when its runner died, for… | `packages/agent-factory/src/wave/wave-record.ts:425-427` |
| [`waveTasksMerged`](#interface-waveTasksMerged) | constant | ×1 | ×1 | A wave past building: its tasks are all merged into its central branch and no message or handoff wakes its orchestrator. | `packages/agent-factory/src/wave/wave-record.ts:82` |
| [`StageFacts`](#interface-StageFacts) | type | ×0 | ×0 | What the active stages are judged on: the stored stage, its tasks' states, whether its scouts and its orchestrator work… | `packages/agent-factory/src/wave/wave-record.ts:60` |
| [`TaskHandoff`](#interface-TaskHandoff) | type | ×0 | ×0 | A wave task's handoff (contract coder-hand-over): null when its coder handed over nothing and it is not `done`, or it… | `packages/agent-factory/src/wave/wave-record.ts:689` |
| [`WaveMinorsTask`](#interface-WaveMinorsTask) | type | ×0 | ×0 | A minors task of the wave: its key, the ids of the plan's points it was given, whether it is the wave's closing one. | `packages/agent-factory/src/wave/wave-record.ts:411` |

<a id="interface-WaveFold"></a>

**`WaveFold`** · `packages/agent-factory/src/wave/wave-record.ts:349-405` · interface · ×38 files · ×220 uses

```ts
export interface WaveFold extends WaveDeclaration
```

Everything of a `WaveView` that needs no task state, and the last stage event's `detail`.

<a id="interface-WaveFile"></a>

**`WaveFile`** · `packages/agent-factory/src/wave/wave-record.ts:316-318` · interface · ×32 files · ×91 uses

```ts
export interface WaveFile extends FoldedWave
```

<a id="interface-waveFinal"></a>

**`waveFinal`** · `packages/agent-factory/src/wave/wave-record.ts:78` · constant · ×32 files · ×68 uses

```ts
export const waveFinal
```

<a id="interface-WaveEvent"></a>

**`WaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:135-225` · type · ×16 files · ×69 uses

```ts
export type WaveEvent
```

One line after the declaration.

<a id="interface-NewWaveEvent"></a>

**`NewWaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:280` · type · ×14 files · ×39 uses

```ts
export type NewWaveEvent
```

An event to append; `at` defaults to now.

<a id="interface-WaveDigest"></a>

**`WaveDigest`** · `packages/agent-factory/src/wave/wave-record.ts:289-297` · interface · ×9 files · ×50 uses

```ts
export interface WaveDigest
```

What the readers of a plan's waves need of each: an open wave has its whole fold too (`isOpenWave`), an ended one only this.

<a id="interface-WaveFinalReview"></a>

**`WaveFinalReview`** · `packages/agent-factory/src/wave/wave-record.ts:119` · type · ×8 files · ×16 uses

```ts
export type WaveFinalReview
```

One final review of the wave. `contracts`: the hash of the contracts it was given under, without the wave's own
`decisions` (null: none; absent: recorded by an earlier release, unknown). `tree`: the git tree it judged; absent
without a reviewer run and in an event of an older release.

<a id="interface-WaveTaskReview"></a>

**`WaveTaskReview`** · `packages/agent-factory/src/wave/wave-record.ts:113` · type · ×7 files · ×14 uses

```ts
export type WaveTaskReview
```

One review of a task of a wave (`review-each.ts`): `key`/`taskId` the task, `round` the task's round
judged, `tree` the task worktree's tree it judged on `base` (the next review's diff starts there while the base stays),
`contracts` the hash of the contracts' text in its prompt (null: none), `change` the patch id of `tree` against
`base`: a later round with the same change takes an approval over unreviewed. `error`: why a failed run failed.

<a id="interface-FoldedTask"></a>

**`FoldedTask`** · `packages/agent-factory/src/wave/wave-record.ts:324-346` · type · ×6 files · ×15 uses

```ts
export type FoldedTask
```

A wave's task as the log knows it: `started` and `sessionId` set by the `task` event that started it. `dropped`: never
started, and a later `tasks` event dropped it (it could never start, or `tasks.cancel` cancelled it pending); it counts as cancelled.

<a id="interface-isOpenWave"></a>

**`isOpenWave`** · `packages/agent-factory/src/wave/wave-record.ts:299` · constant · ×6 files · ×9 uses

```ts
export const isOpenWave
```

<a id="interface-EndedFold"></a>

**`EndedFold`** · `packages/agent-factory/src/wave/wave-record.ts:422` · type · ×5 files · ×13 uses

```ts
export type EndedFold
```

An ended wave's fold with its kept record.

<a id="interface-JudgedReview"></a>

**`JudgedReview`** · `packages/agent-factory/src/wave/wave-record.ts:104` · type · ×5 files · ×13 uses

```ts
export type JudgedReview
```

A review as the fold holds it. `findings`: all open after it, those carried over from the review before included.
`answers`: how whoever fixes answered the earlier findings it was given; `earlier`: what the reviewer said of them.
Both absent when it was given none and in an event of an older release.
`ruled`: the wave's orchestrator had its turn on the review's disputed findings (`finding_ruling`), `at` its end.

<a id="interface-waveCentral"></a>

**`waveCentral`** · `packages/agent-factory/src/wave/wave-record.ts:408` · constant · ×5 files · ×8 uses

```ts
export const waveCentral
```

The wave's central branch as the shared code of `central-worktree/` takes it.

<a id="interface-FoldedWave"></a>

**`FoldedWave`** · `packages/agent-factory/src/wave/wave-record.ts:283-286` · interface · ×4 files · ×11 uses

```ts
export interface FoldedWave
```

A wave as its kept fold tells it, its events not read.

<a id="interface-WaveConflict"></a>

**`WaveConflict`** · `packages/agent-factory/src/wave/wave-record.ts:127` · type · ×3 files · ×7 uses

```ts
export type WaveConflict
```

Bringing the target or a source (`from`) in conflicted: the task `key` resolves it, whose worktree holds the wave's
central branch `head` with the commit `onto` merged in and the markers left (`wave-fixes.ts`). `files`: the conflicting
paths. `from` is missing in logs of finished waves of earlier releases: the target.

<a id="interface-WaveTaskEntry"></a>

**`WaveTaskEntry`** · `packages/agent-factory/src/wave/wave-record.ts:35` · type · ×3 files · ×4 uses

```ts
export type WaveTaskEntry
```

A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,
`[A-Za-z0-9._-]+`; `after` = keys of the same wave; `model`: which tier this task's coder runs on, absent: the last
of the wave's `roles.coder`, resolved against the wave's stored settings when the task starts. `id`: the task's id,
given when it is declared and taken by its launch. `review`: the wave's reviewer judges this task before it merges;
absent: only the wave's final review sees its change.

<a id="interface-awaitsWaveRuling"></a>

**`awaitsWaveRuling`** · `packages/agent-factory/src/wave/wave-record.ts:263-271` · function · ×3 files · ×3 uses

```ts
export function awaitsWaveRuling(stage: WaveStage, isOrchestrated: boolean, events: readonly WaveEvent[]): boolean
```

Whether an orchestrated wave still awaits its orchestrator's ruling on the wave: its rejection, or its own suites
failing (blocked `gates` right after a failed `gate` event). A failed gate proof blocks `building` with no `gate`
event before its stage event and stays the supervisor's, as does `infra`.

<a id="interface-givenTaskCount"></a>

**`givenTaskCount`** · `packages/agent-factory/src/wave/wave-record.ts:414-416` · function · ×3 files · ×3 uses

```ts
export function givenTaskCount(fold: Pick<WaveFold, "tasks" | "fixes" | "conflicts" | "minorsTasks">): number
```

How many tasks the wave was given: the factory's fix, conflict and minors tasks do not count.

<a id="interface-orchestratorTurnAt"></a>

**`orchestratorTurnAt`** · `packages/agent-factory/src/wave/wave-record.ts:655-659` · function · ×3 files · ×3 uses

```ts
export function orchestratorTurnAt(events: readonly WaveEvent[], at: string): OrchestratorTurn | null
```

The turn recorded by the wave's latest orchestrator launch at or before `at`; null: none, or one launched without a turn.

<a id="interface-waveClosed"></a>

**`waveClosed`** · `packages/agent-factory/src/wave/wave-record.ts:80` · constant · ×3 files · ×3 uses

```ts
export const waveClosed
```

<a id="interface-OrchestratorTurn"></a>

**`OrchestratorTurn`** · `packages/agent-factory/src/wave/wave-record.ts:652` · type · ×2 files · ×2 uses

```ts
export type OrchestratorTurn
```

What an orchestrator turn works on, recorded at its launch: orchestrating, a ruling, a relay, the wave's changelog entry; in logs of earlier releases also a coder's question (`task`: its key).

<a id="interface-OwnerNote"></a>

**`OwnerNote`** · `packages/agent-factory/src/wave/wave-record.ts:132` · type · ×2 files · ×2 uses

```ts
export type OwnerNote
```

An entry of a wave's closing that the owner sees, uses or must decide.

<a id="interface-OwnerNoteSection"></a>

**`OwnerNoteSection`** · `packages/agent-factory/src/wave/wave-record.ts:130` · type · ×2 files · ×4 uses

```ts
export type OwnerNoteSection
```

The owner-notes section an orchestrator's entry marked `owner` goes to: owner_changes, deviations, limits, follow_ups in turn.

<a id="interface-WaveTaskPass"></a>

**`WaveTaskPass`** · `packages/agent-factory/src/wave/wave-record.ts:121` · type · ×2 files · ×4 uses

```ts
export type WaveTaskPass
```

A passed `round` of a task without a review of its own: `tree` on `base` goes on to its merge as it is, and tasks stack on it.

<a id="interface-applyWaveEvent"></a>

**`applyWaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:481-616` · function · ×2 files · ×2 uses

```ts
export function applyWaveEvent(fold: WaveFold, declaration: WaveDeclaration, event: WaveEvent): void
```

Applies one event to `fold` in place.

<a id="interface-awaitsRuling"></a>

**`awaitsRuling`** · `packages/agent-factory/src/wave/wave-record.ts:239-242` · function · ×2 files · ×2 uses

```ts
export function awaitsRuling(events: readonly WaveEvent[], key: string | null, since: string): boolean
```

Whether the orchestrator of an orchestrated wave rules on the block of task `key` (null: the rejection) since `since`.

<a id="interface-awaitsStandstillTurn"></a>

**`awaitsStandstillTurn`** · `packages/agent-factory/src/wave/wave-record.ts:248-255` · function · ×2 files · ×3 uses

```ts
export function awaitsStandstillTurn(events: readonly WaveEvent[], isOrchestrated: boolean, standstill: Pick<Standstill, "since" | "tasks">): boolean
```

Whether the wave's orchestrator is still to be told of `standstill`; false for a wave without an orchestrator. A ruling
on one of its tasks since then told it already.

<a id="interface-initialFold"></a>

**`initialFold`** · `packages/agent-factory/src/wave/wave-record.ts:430-437` · function · ×2 files · ×2 uses

```ts
export function initialFold(declaration: WaveDeclaration): WaveFold
```

A declared wave's state: `building` (`orchestrating` with a goal), `queued` with `after` or `isQueued`.

<a id="interface-isBlockedByGates"></a>

**`isBlockedByGates`** · `packages/agent-factory/src/wave/wave-record.ts:57` · constant · ×2 files · ×3 uses

```ts
export const isBlockedByGates
```

Blocked by a failed gate proof of its base or a failed suite: a green target tip may cure it (`retryOnGreenTarget`).

<a id="interface-isRoundsBlock"></a>

**`isRoundsBlock`** · `packages/agent-factory/src/wave/wave-record.ts:274-276` · function · ×2 files · ×2 uses

```ts
export function isRoundsBlock(task: { state: State | null; reason: string | null; running: boolean; interrupted: boolean }): boolean
```

A wave task's block its orchestrator rules on: its rounds used up (`max_rounds: <gates or review>`) or stopped at the output limit (`output limit`), its runner gone.

<a id="interface-passedOnNoteIndex"></a>

**`passedOnNoteIndex`** · `packages/agent-factory/src/wave/wave-record.ts:665-668` · function · ×2 files · ×2 uses

```ts
export function passedOnNoteIndex(task: { id: string; at: string | null }, events: readonly WaveEvent[]): number
```

The index of the last note that left the question `task` waits on since its state entry to the supervisor; -1 while
none did (an older note is about an earlier question).

<a id="interface-untoldContractChanges"></a>

**`untoldContractChanges`** · `packages/agent-factory/src/wave/wave-record.ts:671-677` · function · ×2 files · ×3 uses

```ts
export function untoldContractChanges(events: readonly WaveEvent[], waveId: string): Extract<WaveEvent, { kind: "contract" }>[]
```

The contract changes no turn of the wave's orchestrator was told yet; never its own writes.

<a id="interface-waveLanding"></a>

**`waveLanding`** · `packages/agent-factory/src/wave/wave-record.ts:622-631` · function · ×2 files · ×3 uses

```ts
export function waveLanding({ declaration, fold, events }: WaveFile): Landing
```

The changelog entry of a merged or merging wave: its orchestrator's text, else what its closing says the owner can do
now, else its tasks' titles.

<a id="interface-waveRests"></a>

**`waveRests`** · `packages/agent-factory/src/wave/wave-record.ts:54` · constant · ×2 files · ×3 uses

```ts
export const waveRests
```

<a id="interface-DEFAULT_THINKING"></a>

**`DEFAULT_THINKING`** · `packages/agent-factory/src/wave/wave-record.ts:96` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_THINKING: ThinkingLevel
```

The level of a wave whose declaration names none.

<a id="interface-activeStages"></a>

**`activeStages`** · `packages/agent-factory/src/wave/wave-record.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function activeStages(facts: StageFacts): string[]
```

<a id="interface-gateProofWaitDetail"></a>

**`gateProofWaitDetail`** · `packages/agent-factory/src/wave/wave-record.ts:231` · constant · ×1 files · ×1 uses

```ts
export const gateProofWaitDetail
```

The `detail` of a `building` stage event whose tasks wait for the gate proof `proof` of `target`.

<a id="interface-hasClosingMinorsTask"></a>

**`hasClosingMinorsTask`** · `packages/agent-factory/src/wave/wave-record.ts:419` · constant · ×1 files · ×3 uses

```ts
export const hasClosingMinorsTask
```

Whether the wave has its closing minors task: from then on its review runs its gates only and it merges.

<a id="interface-isGateProofWaitDetail"></a>

**`isGateProofWaitDetail`** · `packages/agent-factory/src/wave/wave-record.ts:233` · constant · ×1 files · ×1 uses

```ts
export const isGateProofWaitDetail
```

<a id="interface-isPlanComplete"></a>

**`isPlanComplete`** · `packages/agent-factory/src/wave/wave-record.ts:646-649` · function · ×1 files · ×1 uses

```ts
export function isPlanComplete(events: readonly WaveEvent[]): boolean
```

Whether the orchestrator's last closing says the wave needs no further task as far as it knows; false before any.

<a id="interface-landingCommitOf"></a>

**`landingCommitOf`** · `packages/agent-factory/src/wave/wave-record.ts:634-636` · function · ×1 files · ×1 uses

```ts
export function landingCommitOf(events: readonly WaveEvent[]): LandingCommit | null
```

The last commit message the wave's orchestrator gave, also when a later question for one failed; null without any.

<a id="interface-milestoneEnded"></a>

**`milestoneEnded`** · `packages/agent-factory/src/wave/wave-record.ts:90-92` · function · ×1 files · ×1 uses

```ts
export function milestoneEnded(stages: readonly WaveStage[]): boolean
```

Whether a milestone with its waves at `stages` has ended: every one final and one merged (a milestone with nothing merged was given up).

<a id="interface-orchestratedGoal"></a>

**`orchestratedGoal`** · `packages/agent-factory/src/wave/wave-record.ts:639-643` · function · ×1 files · ×1 uses

```ts
export function orchestratedGoal(file: Pick<WaveFile, "declaration" | "events">): string | null
```

The goal the orchestrator's last finished turn was given, null before any.

<a id="interface-tagPrefix"></a>

**`tagPrefix`** · `packages/agent-factory/src/wave/wave-record.ts:85-87` · function · ×1 files · ×1 uses

```ts
export function tagPrefix(tag: string): string
```

A milestone's tag prefix: the tag up to and including its last `/`; a one-segment tag: "".

<a id="interface-untoldHandoffs"></a>

**`untoldHandoffs`** · `packages/agent-factory/src/wave/wave-record.ts:692-695` · function · ×1 files · ×2 uses

```ts
export function untoldHandoffs(events: readonly WaveEvent[], tasks: readonly TaskHandoff[]): (TaskHandoff & { handoff: string })[]
```

The handoffs of `tasks` no turn of the wave's orchestrator was told yet; never an absent one.

<a id="interface-untoldStuckTests"></a>

**`untoldStuckTests`** · `packages/agent-factory/src/wave/wave-record.ts:698-701` · function · ×1 files · ×1 uses

```ts
export function untoldStuckTests(events: readonly WaveEvent[], stuck: readonly StuckTest[]): StuckTest[]
```

The reports of `stuck` no turn of the wave's orchestrator was told yet.

<a id="interface-untoldSyncMessages"></a>

**`untoldSyncMessages`** · `packages/agent-factory/src/wave/wave-record.ts:680-683` · function · ×1 files · ×2 uses

```ts
export function untoldSyncMessages(events: readonly WaveEvent[], syncs: readonly { at: string; message: string | null; hasConflict?: boolean }[]): { at: string; message: string; hasConflict: boolean }[]
```

The `syncs` with a message (the wave's, oldest first) no turn of its orchestrator was told yet; a silent sync (null) is never told.

<a id="interface-waveAttention"></a>

**`waveAttention`** · `packages/agent-factory/src/wave/wave-record.ts:79` · constant · ×1 files · ×1 uses

```ts
export const waveAttention
```

<a id="interface-waveDigest"></a>

**`waveDigest`** · `packages/agent-factory/src/wave/wave-record.ts:302-314` · function · ×1 files · ×1 uses

```ts
export function waveDigest({ fold }: FoldedWave): WaveDigest
```

An ended wave reduced to a `WaveDigest`; a change of it raises `ENDED_WAVE_VERSION` in `wave-store.ts`.

<a id="interface-waveSpentUntil"></a>

**`waveSpentUntil`** · `packages/agent-factory/src/wave/wave-record.ts:425-427` · function · ×1 files · ×1 uses

```ts
export function waveSpentUntil(fold: WaveFold, interrupted: boolean, now: string): Spent<WaveStage>["ms"]
```

The wave's wall time by stage until `now`: the open span counts for its stage, for `blocked` when its runner died, for none once final.

<a id="interface-waveTasksMerged"></a>

**`waveTasksMerged`** · `packages/agent-factory/src/wave/wave-record.ts:82` · constant · ×1 files · ×1 uses

```ts
export const waveTasksMerged
```

A wave past building: its tasks are all merged into its central branch and no message or handoff wakes its orchestrator.

<a id="interface-StageFacts"></a>

**`StageFacts`** · `packages/agent-factory/src/wave/wave-record.ts:60` · type · ×0 files · ×0 uses

```ts
export type StageFacts
```

What the active stages are judged on: the stored stage, its tasks' states, whether its scouts and its orchestrator work for it.

<a id="interface-TaskHandoff"></a>

**`TaskHandoff`** · `packages/agent-factory/src/wave/wave-record.ts:689` · type · ×0 files · ×0 uses

```ts
export type TaskHandoff
```

A wave task's handoff (contract coder-hand-over): null when its coder handed over nothing and it is not `done`, or it is cancelled or not started.
`hasOpenPoints`: it leaves something open, as one without a hand-over does.

<a id="interface-WaveMinorsTask"></a>

**`WaveMinorsTask`** · `packages/agent-factory/src/wave/wave-record.ts:411` · type · ×0 files · ×0 uses

```ts
export type WaveMinorsTask
```

A minors task of the wave: its key, the ids of the plan's points it was given, whether it is the wave's closing one.
