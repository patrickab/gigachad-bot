# `packages/agent-factory/src/wave`

The wave runner process: drives one wave through orchestrating, building, review and merge, with its orchestrator turns.

A wave's detached runner process loops over the wave's log and acts on its stage, so a wave rests and resumes from the log alone. Its stage modules share process state (stop flag, background jobs, stage changes) and receive what lies above wave (the `factory` tool, the plan's steps) from the runner entry.

## Boundaries

- Imports from actions/, plan/ and pi/ only at the runner entry and its plan-stage hand-down; stage modules take them as parameters

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                         | Description |
| ------------------------------------------------------------ | --- |
| [`contracts.ts`](wave/contracts.ts.md)                       | Contracts: memory-store facts a wave's tasks work by (`&lt;store>/run/contract/&lt;name>/&lt;fact>`, or one document… |
| [`gates-prove.ts`](wave/gates-prove.ts.md)                   | The gate proof: `merge_gates` of a branch's `factory.yaml` run on its tip in a worktree of its own, in the background,… |
| [`orchestrator-session.ts`](wave/orchestrator-session.ts.md) | A wave's orchestrator session as a look reads it (`readWaveOrchestrator`): its turns with their calls, answers and… |
| [`orchestrator.ts`](wave/orchestrator.ts.md)                 | Runs a wave's orchestrator turns (orchestrating, coder-question answer, ruling, relay) in one resumed Pi session. |
| [`release-promotion.ts`](wave/release-promotion.ts.md)       | The factory's release against its repository's master (`release.status`) and a promotion started by an action… |
| [`review-each.ts`](wave/review-each.ts.md)                   | Runs the wave's per-task reviews concurrently and its final review, and hands each task verdict to its task. |
| [`review-preview.ts`](wave/review-preview.ts.md)             | The running preview around a wave's final review, its one UI check (contracts review-preview, review-ui-checks,… |
| [`role-figures.ts`](wave/role-figures.ts.md)                 | The role figures of a wave's table (contract agent-table) that come from the wave's records and git, one function per… |
| [`scout-caller.ts`](wave/scout-caller.ts.md)                 | Who starts a scout (`scoutCallerOf`): the owner of the pi-slot folder it is started in (a wave, a plan, a task), else… |
| [`wave-build.ts`](wave/wave-build.ts.md)                     | The wave runner's look for orchestrating and building waves: starts tasks, task reviews and the orchestrator turn due. |
| [`wave-cancel.ts`](wave/wave-cancel.ts.md)                   | A wave cancelled (`cancelWave`, `waves.cancel`) and the clean-up after it: its scouts and tasks cancelled, a conflict… |
| [`wave-declare.ts`](wave/wave-declare.ts.md)                 | Declaring a wave (`declareWave`) and adding its tasks (`addWaveTasks`), with the checks of their params. |
| [`wave-fixes.ts`](wave/wave-fixes.ts.md)                     | The fix tasks the factory adds itself: a wave's conflict tasks and the reviewer's `fix:` tasks. The fix of a plan's… |
| [`wave-kept.ts`](wave/wave-kept.ts.md)                       | The kept record of a final wave: its runs and its tasks' facts as its look computed them and its table (`keptOf`, the… |
| [`wave-message.ts`](wave/wave-message.ts.md)                 | `waves.message`: a message to a wave's orchestrator (`messageOrchestrator`), one `message` event on its log. |
| [`wave-process.ts`](wave/wave-process.ts.md)                 | What the wave runner process's steps share: its `CommandRunner` and stop flag, the log, stage changes, the held review… |
| [`wave-proof-gate.ts`](wave/wave-proof-gate.ts.md)           | The proof gate of a wave: its tasks start only once the gate proof of its base passed (`proofGate`), and `waves.retry`… |
| [`wave-queue.ts`](wave/wave-queue.ts.md)                     | The queue of waves that wait for others (`after`): resolving the names `after` gives, the look at the waves a wave… |
| [`wave-record.ts`](wave/wave-record.ts.md)                   | A wave's record: its declaration types, its events and the fold from them to its state, with the stage table and the… |
| [`wave-remove.ts`](wave/wave-remove.ts.md)                   | `waves.remove`: a wave's record deleted with its tasks (`removeWaveWithTasks`), and its branch when nothing of it can… |
| [`wave-retry.ts`](wave/wave-retry.ts.md)                     | `waves.retry`: a blocked or interrupted wave run again (`retryWave`), with its interrupted tasks. |
| [`wave-review.ts`](wave/wave-review.ts.md)                   | The wave runner's stages reviewing and merging: the wave review, its gates and suites, the merge as one commit. The… |
| [`wave-runner.ts`](wave/wave-runner.ts.md)                   | The detached process that drives one wave to rest: `bun wave-runner.ts &lt;wave id>`. No Pi session: the pure steps… |
| [`wave-store.ts`](wave/wave-store.ts.md)                     | A wave's files and runner: its log with the kept fold, the per-repository index, the markers, the plan-store scans and… |
| [`wave-table.ts`](wave/wave-table.ts.md)                     | A wave's table (contract agent-table): one row per agent of its look with its session figures, wall time, cost and its… |
| [`wave-task-start.ts`](wave/wave-task-start.ts.md)           | Starting a wave's tasks (`startWaveTasks`), the wave runner's scheduler: which tasks may start is `wave-tasks.ts`'s,… |
| [`wave-task-steps.ts`](wave/wave-task-steps.ts.md)           | The steps of a task that read or change its wave: the one lookup of a task (an id or a unique prefix, or a wave and the… |
| [`wave-tasks.ts`](wave/wave-tasks.ts.md)                     | A wave's tasks: when each may start (from the wave's fold and its tasks' states) and the checks of the task specs a… |
| [`wave-test-kit.ts`](wave/wave-test-kit.ts.md)               | What the wave runner's tests share: real git repos in a temp dir, the wave's tasks as records with sessions of their… |
| [`wave-update.ts`](wave/wave-update.ts.md)                   | A declared wave adjusted: `updateTask` (`tasks.update`) and `updateWave` (`waves.update`), a coder's handover… |
| [`wave-views.ts`](wave/wave-views.ts.md)                     | The wave as clients see it: its look (`lookWave`), its tasks' views (`taskView`, `waveTaskViews`), its agents' rows… |
| [`wave-wait.ts`](wave/wave-wait.ts.md)                       | `tasks.wait`, the supervisor's completion signal: `waitForTasks` polls the watched tasks, waves and gate proofs until… |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/task/`](task.md)

## Imported by

- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/scenarios/`](scenarios.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listWaves`](wave/wave-store.ts.md#interface-listWaves) | function | ×14 | ×20 | The waves `filter` chooses (`WaveFilter`), oldest first; waves declared in the same millisecond by id (stable, not… | `packages/agent-factory/src/wave/wave-store.ts:280-290` |
| [`WaveFile`](wave/wave-record.ts.md#interface-WaveFile) | interface | ×13 | ×30 |  | `packages/agent-factory/src/wave/wave-record.ts:207-211` |
| [`waveFinal`](wave/wave-record.ts.md#interface-waveFinal) | constant | ×12 | ×21 |  | `packages/agent-factory/src/wave/wave-record.ts:67` |
| [`planNameOf`](wave/wave-store.ts.md#interface-planNameOf) | function | ×11 | ×18 | The plan name of a store `&lt;repo dir>/&lt;plan name>`. | `packages/agent-factory/src/wave/wave-store.ts:313-315` |
| [`lookWave`](wave/wave-views.ts.md#interface-lookWave) | function | ×8 | ×10 | The wave `id` as clients see it: its fold, its tasks' states and usage, whether its runner lives, its agents and runs.… | `packages/agent-factory/src/wave/wave-views.ts:170-230` |
| [`findWave`](wave/wave-store.ts.md#interface-findWave) | function | ×7 | ×11 | The wave `name` names: its id or a unique prefix of it, else its tag (the newest wave carrying it that is not… | `packages/agent-factory/src/wave/wave-store.ts:462-471` |
| [`WaveFold`](wave/wave-record.ts.md#interface-WaveFold) | interface | ×6 | ×27 | Everything of a `WaveView` that needs no task state, and the last stage event's `detail`. | `packages/agent-factory/src/wave/wave-record.ts:238-282` |
| [`noteToSupervisor`](wave/wave-store.ts.md#interface-noteToSupervisor) | function | ×5 | ×10 | The reviewer's `notify_supervisor`: one `note` event, which `notify.ts` turns into one notice to the wave's origin. | `packages/agent-factory/src/wave/wave-store.ts:479-481` |
| [`ProofView`](wave/gates-prove.ts.md#interface-ProofView) | interface | ×4 | ×7 |  | `packages/agent-factory/src/wave/gates-prove.ts:60-70` |
| [`WaveEvent`](wave/wave-record.ts.md#interface-WaveEvent) | type | ×4 | ×12 | One line after the declaration. | `packages/agent-factory/src/wave/wave-record.ts:107-171` |
| [`WaveLook`](wave/wave-views.ts.md#interface-WaveLook) | type | ×4 | ×5 | A wave's view and the log it was folded from (a notice keys on it), its agents, when it left the queue and when it… | `packages/agent-factory/src/wave/wave-views.ts:134` |
| [`CONTRACT_DIR`](wave/contracts.ts.md#interface-CONTRACT_DIR) | constant | ×3 | ×3 |  | `packages/agent-factory/src/wave/contracts.ts:32` |
| [`EndedFold`](wave/wave-record.ts.md#interface-EndedFold) | type | ×3 | ×8 | An ended wave's fold with its kept record. | `packages/agent-factory/src/wave/wave-record.ts:296` |
| [`ORCHESTRATOR_WAVE_ENV`](wave/orchestrator.ts.md#interface-ORCHESTRATOR_WAVE_ENV) | constant | ×3 | ×4 |  | `packages/agent-factory/src/wave/orchestrator.ts:73` |
| [`declareWave`](wave/wave-declare.ts.md#interface-declareWave) | function | ×3 | ×3 | Declares a wave (`waves.start`) and pokes its runner; answers its view. | `packages/agent-factory/src/wave/wave-declare.ts:118-198` |
| [`proofView`](wave/gates-prove.ts.md#interface-proofView) | function | ×3 | ×3 |  | `packages/agent-factory/src/wave/gates-prove.ts:118-120` |
| [`readWave`](wave/wave-store.ts.md#interface-readWave) | function | ×3 | ×4 | The wave's file. A missing wave is a `not_found` `FactoryError`; a log without its declaration an `Error` naming it. | `packages/agent-factory/src/wave/wave-store.ts:269-274` |
| [`taskView`](wave/wave-views.ts.md#interface-taskView) | function | ×3 | ×7 |  | `packages/agent-factory/src/wave/wave-views.ts:42-44` |
| [`waveTaskViews`](wave/wave-views.ts.md#interface-waveTaskViews) | function | ×3 | ×3 | The looks of the wave's started tasks by key (`taskLook`), with their views and wall time by state as maps of their… | `packages/agent-factory/src/wave/wave-views.ts:71-95` |
| [`ContractChange`](wave/contracts.ts.md#interface-ContractChange) | type | ×2 | ×3 | One changed part of a contract: a whole fact or document, or the lines of it that differ. | `packages/agent-factory/src/wave/contracts.ts:178-187` |
| [`ListingReads`](wave/wave-views.ts.md#interface-ListingReads) | type | ×2 | ×2 | What a listing reads once for all its waves: every task record by id. | `packages/agent-factory/src/wave/wave-views.ts:64` |
| [`MessageSender`](wave/wave-task-steps.ts.md#interface-MessageSender) | type | ×2 | ×2 | Who sent a task a message: the orchestrator through its `factory` tool, the supervisor through any other call. | `packages/agent-factory/src/wave/wave-task-steps.ts:197` |
| [`ORCHESTRATOR_PLAN_ENV`](wave/orchestrator.ts.md#interface-ORCHESTRATOR_PLAN_ENV) | constant | ×2 | ×3 |  | `packages/agent-factory/src/wave/orchestrator.ts:72` |
| [`ORCHESTRATOR_QUESTION_TASK_ENV`](wave/orchestrator.ts.md#interface-ORCHESTRATOR_QUESTION_TASK_ENV) | constant | ×2 | ×2 | The task whose coder's question the orchestrator's turn answers: its `ask_supervisor` passes that question on. | `packages/agent-factory/src/wave/orchestrator.ts:75` |
| [`ORCHESTRATOR_WORKTREE_ENV`](wave/orchestrator.ts.md#interface-ORCHESTRATOR_WORKTREE_ENV) | constant | ×2 | ×2 |  | `packages/agent-factory/src/wave/orchestrator.ts:76` |
| [`OrchestrationClosing`](wave/orchestrator.ts.md#interface-OrchestrationClosing) | type | ×2 | ×3 | The orchestrator's closing of a wave, restated in full by every `orchestration_done`. | `packages/agent-factory/src/wave/orchestrator.ts:85-93` |
| [`OwnerNoteSection`](wave/wave-record.ts.md#interface-OwnerNoteSection) | type | ×2 | ×4 | The owner-notes section an orchestrator's entry marked `owner` goes to: owner_changes, deviations, limits, follow_ups… | `packages/agent-factory/src/wave/wave-record.ts:102` |
| [`WaveTaskReview`](wave/wave-record.ts.md#interface-WaveTaskReview) | type | ×2 | ×2 | One review of a task of a wave (`review-each.ts`): `key`/`taskId` the task, `round` the task's round judged, `tree` the… | `packages/agent-factory/src/wave/wave-record.ts:93` |
| [`appendWaveEvents`](wave/wave-store.ts.md#interface-appendWaveEvents) | function | ×2 | ×2 | Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold… | `packages/agent-factory/src/wave/wave-store.ts:231-246` |
| [`baseProof`](wave/gates-prove.ts.md#interface-baseProof) | function | ×2 | ×2 | The proof the tasks of a wave on `commit` wait for, null when the tip is known green without one: it has no… | `packages/agent-factory/src/wave/gates-prove.ts:212-215` |
| [`byStarted`](wave/wave-views.ts.md#interface-byStarted) | function | ×2 | ×2 |  | `packages/agent-factory/src/wave/wave-views.ts:162-164` |
| [`commitSubjects`](wave/wave-fixes.ts.md#interface-commitSubjects) | function | ×2 | ×3 | The subjects of `base..tip`'s commits on `files` as bullets, at most `SUBJECTS_SHOWN`. | `packages/agent-factory/src/wave/wave-fixes.ts:106-111` |
| [`findTask`](wave/wave-task-steps.ts.md#interface-findTask) | function | ×2 | ×6 | The task whose id is `id` or starts with it; a wave's pending task is refused. | `packages/agent-factory/src/wave/wave-task-steps.ts:51-55` |
| [`findTaskOrPending`](wave/wave-task-steps.ts.md#interface-findTaskOrPending) | function | ×2 | ×3 | The task whose id is `id` or starts with it: its record, else the first such pending task of the waves. | `packages/agent-factory/src/wave/wave-task-steps.ts:34-46` |
| [`handOver`](wave/wave-update.ts.md#interface-handOver) | function | ×2 | ×2 | A coder's handover (`factory_note`) from its task `fromTaskId` to the task `key` of the same wave: appended to its… | `packages/agent-factory/src/wave/wave-update.ts:255-280` |
| [`isPending`](wave/wave-task-steps.ts.md#interface-isPending) | constant | ×2 | ×3 |  | `packages/agent-factory/src/wave/wave-task-steps.ts:48` |
| [`isWavesAddCall`](wave/orchestrator-session.ts.md#interface-isWavesAddCall) | constant | ×2 | ×2 | An orchestrator's `factory` call adding tasks to its wave (`waves.add`). | `packages/agent-factory/src/wave/orchestrator-session.ts:26` |
| [`pokeWave`](wave/wave-store.ts.md#interface-pokeWave) | function | ×2 | ×2 | Makes the wave's runner look at the wave: the marker, then a new runner with `env` (default `process.env`) unless a… | `packages/agent-factory/src/wave/wave-store.ts:101-114` |
| [`redProof`](wave/gates-prove.ts.md#interface-redProof) | function | ×2 | ×2 | The latest failing proof of `commit` in `repo` while no proof of it passed or runs (`baseProof` would start one). | `packages/agent-factory/src/wave/gates-prove.ts:249-253` |
| [`scoutAgentRow`](wave/wave-views.ts.md#interface-scoutAgentRow) | function | ×2 | ×3 |  | `packages/agent-factory/src/wave/wave-views.ts:321-327` |
| [`startLoneTask`](wave/wave-task-steps.ts.md#interface-startLoneTask) | function | ×2 | ×2 | A task outside a wave launched on `target`, by default the branch checked out in `cwd` (`tasks.start`), once its models… | `packages/agent-factory/src/wave/wave-task-steps.ts:282-296` |
| [`stopWaveRunners`](wave/wave-store.ts.md#interface-stopWaveRunners) | function | ×2 | ×2 | Ends the wave's runners (SIGTERM: the runner cancels its commands and lets the lock go). | `packages/agent-factory/src/wave/wave-store.ts:132-134` |
| [`storeDependencies`](wave/wave-store.ts.md#interface-storeDependencies) | function | ×2 | ×2 | The plan store's dependencies: those of its most recently declared wave that has any; [] when none has. | `packages/agent-factory/src/wave/wave-store.ts:324-328` |
| [`taskWave`](wave/wave-views.ts.md#interface-taskWave) | function | ×2 | ×2 | What the task's view reads of its wave (`TaskWave`): null outside one, `removed` when its wave is gone. `known`: the… | `packages/agent-factory/src/wave/wave-views.ts:30-40` |
| [`updateWave`](wave/wave-update.ts.md#interface-updateWave) | function | ×2 | ×2 | `waves.update`: title, request, goal and `after` checked and appended under the log lock as one `update` event. | `packages/agent-factory/src/wave/wave-update.ts:193-236` |
| [`waveContractName`](wave/contracts.ts.md#interface-waveContractName) | function | ×2 | ×2 | The contract of the wave's own decisions and file ownership: `wave-` + its tag in the contract alphabet. | `packages/agent-factory/src/wave/contracts.ts:491-493` |
| [`writeWaveContract`](wave/contracts.ts.md#interface-writeWaveContract) | function | ×2 | ×2 | The orchestrator's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; the wave lists it… | `packages/agent-factory/src/wave/contracts.ts:496-501` |
| [`FactoryToolCall`](wave/wave-process.ts.md#interface-FactoryToolCall) | type | ×1 | ×2 | The `factory` tool (`callFactoryTool`) called as the supervisor by the wave's modules (plan stage: `plans.finish`,… | `packages/agent-factory/src/wave/wave-process.ts:50` |
| [`FoldedTask`](wave/wave-record.ts.md#interface-FoldedTask) | type | ×1 | ×1 | A wave's task as the log knows it: `started` and `sessionId` set by the `task` event that started it. `dropped`: never… | `packages/agent-factory/src/wave/wave-record.ts:217-235` |
| [`NewWaveEvent`](wave/wave-record.ts.md#interface-NewWaveEvent) | type | ×1 | ×4 | An event to append; `at` defaults to now. | `packages/agent-factory/src/wave/wave-record.ts:205` |
| [`ORCHESTRATION_DONE_TOOL`](wave/orchestrator.ts.md#interface-ORCHESTRATION_DONE_TOOL) | constant | ×1 | ×6 |  | `packages/agent-factory/src/wave/orchestrator.ts:71` |
| [`OwnerNote`](wave/wave-record.ts.md#interface-OwnerNote) | type | ×1 | ×1 | An entry of a wave's closing that the owner sees, uses or must decide. | `packages/agent-factory/src/wave/wave-record.ts:104` |
| [`Promotion`](wave/release-promotion.ts.md#interface-Promotion) | interface | ×1 | ×2 |  | `packages/agent-factory/src/wave/release-promotion.ts:31-44` |
| [`RECENT_WAVES_MS`](wave/wave-store.ts.md#interface-RECENT_WAVES_MS) | constant | ×1 | ×1 | How long a final wave, from its last write, stays in the default listing and in its repository's index. | `packages/agent-factory/src/wave/wave-store.ts:144` |
| [`ReleaseStatus`](wave/release-promotion.ts.md#interface-ReleaseStatus) | interface | ×1 | ×2 |  | `packages/agent-factory/src/wave/release-promotion.ts:46-62` |
| [`RunPlace`](wave/wave-views.ts.md#interface-RunPlace) | type | ×1 | ×2 | Where a run belongs (contract wave-metrics-specification-39/runs). | `packages/agent-factory/src/wave/wave-views.ts:155` |
| [`WatchedWorkspaces`](wave/wave-wait.ts.md#interface-WatchedWorkspaces) | type | ×1 | ×1 | The workspaces (exact ids) a `tasks.wait` watches, and the reader of their current view. | `packages/agent-factory/src/wave/wave-wait.ts:27` |
| [`WaveDecision`](wave/contracts.ts.md#interface-WaveDecision) | type | ×1 | ×3 | One decision of a wave's contract fact `decisions`, with the reason a later reader needs not to undo it. | `packages/agent-factory/src/wave/contracts.ts:41` |
| [`WaveOrchestrator`](wave/orchestrator-session.ts.md#interface-WaveOrchestrator) | type | ×1 | ×1 | A wave's orchestrator session as read once per look: its turns, its summary, its running turn's subject, the questions… | `packages/agent-factory/src/wave/orchestrator-session.ts:87` |
| [`WavePlanSteps`](wave/wave-declare.ts.md#interface-WavePlanSteps) | type | ×1 | ×1 | The plan steps of declaring or updating a plan's wave (`WAVE_PLAN_STEPS` in `plan-store.ts`), run where its checks… | `packages/agent-factory/src/wave/wave-declare.ts:108-115` |
| [`addWaveTasks`](wave/wave-declare.ts.md#interface-addWaveTasks) | function | ×1 | ×1 | Adds `tasks` (`waves.add`'s, unchecked specs) to the wave `waveId` names and pokes its runner; answers its view. | `packages/agent-factory/src/wave/wave-declare.ts:201-243` |
| [`agentRow`](wave/wave-views.ts.md#interface-agentRow) | function | ×1 | ×1 | The one row builder of every agent, its run (`AgentRun`, contract `metrics`) included: `handle` (`&lt;type>:&lt;id>`, the… | `packages/agent-factory/src/wave/wave-views.ts:145-149` |
| [`appendWaveSync`](wave/wave-store.ts.md#interface-appendWaveSync) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-store.ts:259-261` |
| [`applyContract`](wave/contracts.ts.md#interface-applyContract) | function | ×1 | ×1 | `contracts.apply`: one memory-store op on one fact of the contract `name` of the store `plan`, under the contracts… | `packages/agent-factory/src/wave/contracts.ts:451-468` |
| [`awaitsRuling`](wave/wave-record.ts.md#interface-awaitsRuling) | function | ×1 | ×1 | Whether the orchestrator of an orchestrated wave rules on the block of task `key` (null: the rejection) since `since`. | `packages/agent-factory/src/wave/wave-record.ts:177-180` |
| [`awaitsWaveRuling`](wave/wave-record.ts.md#interface-awaitsWaveRuling) | function | ×1 | ×1 | Whether an orchestrated wave still awaits its orchestrator's ruling on the wave: its rejection, or its own suites… | `packages/agent-factory/src/wave/wave-record.ts:188-196` |
| [`cancelCheckedTask`](wave/wave-task-steps.ts.md#interface-cancelCheckedTask) | function | ×1 | ×1 | `tasks.cancel` of a started task: its refusal, else cancelled. | `packages/agent-factory/src/wave/wave-task-steps.ts:260-263` |
| [`cancelPendingWaveTask`](wave/wave-task-steps.ts.md#interface-cancelPendingWaveTask) | function | ×1 | ×1 | Drops a wave's pending task in one compare-and-append: a `tasks` event with it `dropped`, and an `update` per task… | `packages/agent-factory/src/wave/wave-task-steps.ts:69-86` |
| [`cancelWave`](wave/wave-cancel.ts.md#interface-cancelWave) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-cancel.ts:25-42` |
| [`coderRow`](wave/wave-views.ts.md#interface-coderRow) | function | ×1 | ×1 | A started task's agent (coder or documenter), named by its key: its own usage and its time in state `running`. | `packages/agent-factory/src/wave/wave-views.ts:315-319` |
| [`computeWaveTable`](wave/wave-table.ts.md#interface-computeWaveTable) | function | ×1 | ×1 | The table of the wave as `look` shows it, computed now. | `packages/agent-factory/src/wave/wave-table.ts:52-81` |
| [`contractCheck`](wave/contracts.ts.md#interface-contractCheck) | function | ×1 | ×1 | The task runner's look before a coder turn of the task in session `sessionId`: the follow-ups left on its record and… | `packages/agent-factory/src/wave/contracts.ts:341-372` |
| [`contractKind`](wave/contracts.ts.md#interface-contractKind) | function | ×1 | ×1 | Whether the contract `name` is a directory of facts, one document, or does not exist (null). | `packages/agent-factory/src/wave/contracts.ts:72-75` |
| [`contractsByStability`](wave/contracts.ts.md#interface-contractsByStability) | function | ×1 | ×1 | The plan's contracts by name, then the wave contracts by name: a wave's own contract changes during the wave, and name… | `packages/agent-factory/src/wave/contracts.ts:134-140` |
| [`decisionsFactText`](wave/contracts.ts.md#interface-decisionsFactText) | function | ×1 | ×1 | The text of a wave contract's `decisions` fact: `- &lt;decision>` then `  Why: &lt;reason>` per entry. | `packages/agent-factory/src/wave/contracts.ts:47-51` |
| [`decisionsOfFact`](wave/contracts.ts.md#interface-decisionsOfFact) | function | ×1 | ×1 | The decision texts of a `decisions` fact written by `decisionsFactText`, without their reasons. | `packages/agent-factory/src/wave/contracts.ts:54-57` |
| [`failingProof`](wave/gates-prove.ts.md#interface-failingProof) | function | ×1 | ×1 | The latest failing proof of `commit` in `repo`, if one ended. | `packages/agent-factory/src/wave/gates-prove.ts:244-246` |
| [`isAnsweredAt`](wave/wave-record.ts.md#interface-isAnsweredAt) | constant | ×1 | ×1 | Whether a `message` event follows the event at `index`. | `packages/agent-factory/src/wave/wave-record.ts:491` |
| [`isRoundsBlock`](wave/wave-record.ts.md#interface-isRoundsBlock) | function | ×1 | ×1 | A wave task's block its orchestrator rules on: its rounds used up (`max_rounds: &lt;gates or review>`) or stopped at the… | `packages/agent-factory/src/wave/wave-record.ts:199-201` |
| [`keptOf`](wave/wave-kept.ts.md#interface-keptOf) | function | ×1 | ×1 | The kept record of a final wave from its look: its runs and its tasks' facts, exactly what the look computed, and its… | `packages/agent-factory/src/wave/wave-kept.ts:17-22` |
| [`listedTasks`](wave/wave-views.ts.md#interface-listedTasks) | function | ×1 | ×1 | The listed views of `records`, each wave read once however many of its tasks are listed. | `packages/agent-factory/src/wave/wave-views.ts:50-58` |
| [`liveWaveRunners`](wave/wave-store.ts.md#interface-liveWaveRunners) | function | ×1 | ×1 | The wave's live runner: the holder of its lock (`lockRunner`), named by the wave id; as a list. | `packages/agent-factory/src/wave/wave-store.ts:126-129` |
| [`messageOrchestrator`](wave/wave-message.ts.md#interface-messageOrchestrator) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-message.ts:25-43` |
| [`messageTask`](wave/wave-task-steps.ts.md#interface-messageTask) | function | ×1 | ×1 | `tasks.message`: the checks, then the text delivered (a resting task: through a new runner that takes the task lock; a… | `packages/agent-factory/src/wave/wave-task-steps.ts:205-210` |
| [`milestoneEnded`](wave/wave-record.ts.md#interface-milestoneEnded) | function | ×1 | ×1 | Whether a milestone with its waves at `stages` has ended: every one final and one merged (a milestone with nothing… | `packages/agent-factory/src/wave/wave-record.ts:79-81` |
| [`namedTaskId`](wave/wave-task-steps.ts.md#interface-namedTaskId) | function | ×1 | ×6 | The id of the task `name` names, exactly one way; a name its wave lacks is `not_found`. | `packages/agent-factory/src/wave/wave-task-steps.ts:104-110` |
| [`needsProof`](wave/gates-prove.ts.md#interface-needsProof) | function | ×1 | ×1 | Whether only a proof tells that `commit` is green: it has `merge_gates` and no wave's merge produced it. | `packages/agent-factory/src/wave/gates-prove.ts:218-222` |
| [`onlyAdds`](wave/contracts.ts.md#interface-onlyAdds) | function | ×1 | ×1 | Whether every change only adds text (a change whose old text is not known is no addition). | `packages/agent-factory/src/wave/contracts.ts:271-273` |
| [`openOrchestratorQuestionIndex`](wave/wave-record.ts.md#interface-openOrchestratorQuestionIndex) | function | ×1 | ×1 | The index of the orchestrator's last own question that no `message` event follows; -1 when none. | `packages/agent-factory/src/wave/wave-record.ts:494-497` |
| [`orchestratorHome`](wave/orchestrator.ts.md#interface-orchestratorHome) | function | ×1 | ×1 | The session directory (brief, turn lock) and the session id of the orchestrator of wave `waveId`, beside the wave's… | `packages/agent-factory/src/wave/orchestrator.ts:80-82` |
| [`orchestratorTurnAt`](wave/wave-record.ts.md#interface-orchestratorTurnAt) | function | ×1 | ×1 | The turn recorded by the wave's latest orchestrator launch at or before `at`; null: none, or one launched without a… | `packages/agent-factory/src/wave/wave-record.ts:466-470` |
| [`pokeWaveRunner`](wave/wave-store.ts.md#interface-pokeWaveRunner) | function | ×1 | ×1 | Pokes the wave's runner; a runner that cannot start is `failed`. | `packages/agent-factory/src/wave/wave-store.ts:117-123` |
| [`proofRests`](wave/gates-prove.ts.md#interface-proofRests) | function | ×1 | ×1 | It ends no more by itself: ended, or interrupted. | `packages/agent-factory/src/wave/gates-prove.ts:155-157` |
| [`proofsDir`](wave/gates-prove.ts.md#interface-proofsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/gates-prove.ts:74-76` |
| [`proofsOf`](wave/gates-prove.ts.md#interface-proofsOf) | function | ×1 | ×1 | The views of the proofs Pi session `origin` declared. | `packages/agent-factory/src/wave/gates-prove.ts:165-167` |
| [`proveBranch`](wave/gates-prove.ts.md#interface-proveBranch) | function | ×1 | ×1 | `gates.prove`: a proof of `branch`'s tip in `repo` started; answers its view. | `packages/agent-factory/src/wave/gates-prove.ts:201-205` |
| [`queueMessage`](wave/wave-task-steps.ts.md#interface-queueMessage) | function | ×1 | ×1 | `tasks.message` to a wave's pending task: an `update` event holding the message with its sender line, which… | `packages/agent-factory/src/wave/wave-task-steps.ts:225-240` |
| [`readContract`](wave/contracts.ts.md#interface-readContract) | function | ×1 | ×1 | The facts of the contract `name` (path -> text); an empty map when it does not exist, an error when it cannot be read. | `packages/agent-factory/src/wave/contracts.ts:98-119` |
| [`readWaveFolds`](wave/wave-store.ts.md#interface-readWaveFolds) | function | ×1 | ×1 | The kept fold of every wave linked from `wavesDir()`: one read of its kept fold each while current. A dangling link is… | `packages/agent-factory/src/wave/wave-store.ts:354-360` |
| [`readWaveSyncs`](wave/wave-store.ts.md#interface-readWaveSyncs) | function | ×1 | ×1 | Oldest first; [] when none. | `packages/agent-factory/src/wave/wave-store.ts:264-266` |
| [`releaseStatus`](wave/release-promotion.ts.md#interface-releaseStatus) | function | ×1 | ×1 | The current release against master's head of the factory's repository `repo`. | `packages/agent-factory/src/wave/release-promotion.ts:119-144` |
| [`removeTask`](wave/wave-task-steps.ts.md#interface-removeTask) | function | ×1 | ×1 | `tasks.remove`: its branch and record deleted under the task lock; `dropped` what `force` dropped, or null. | `packages/agent-factory/src/wave/wave-task-steps.ts:266-276` |
| [`removeWaveWithTasks`](wave/wave-remove.ts.md#interface-removeWaveWithTasks) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-remove.ts:25-82` |
| [`retryTask`](wave/wave-task-steps.ts.md#interface-retryTask) | function | ×1 | ×1 | `tasks.retry`: the checked retry, then `message` sent as `tasks.message` sends it, else its wave poked. | `packages/agent-factory/src/wave/wave-task-steps.ts:253-257` |
| [`retryWave`](wave/wave-retry.ts.md#interface-retryWave) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-retry.ts:41-86` |
| [`scoutCallerOf`](wave/scout-caller.ts.md#interface-scoutCallerOf) | function | ×1 | ×1 | The caller of a scout started in `dir` (a real path), the store of its plan and the overrides of the wave whose models… | `packages/agent-factory/src/wave/scout-caller.ts:30-41` |
| [`sessionPart`](wave/wave-views.ts.md#interface-sessionPart) | constant | ×1 | ×1 | What a row takes from a session file it has: its own calls, a session without a call has zero usage. | `packages/agent-factory/src/wave/wave-views.ts:152` |
| [`startPromotion`](wave/release-promotion.ts.md#interface-startPromotion) | function | ×1 | ×1 | `release.promote`: starts the promotion of master's head of `repo`; answers it running. | `packages/agent-factory/src/wave/release-promotion.ts:156-169` |
| [`startProof`](wave/gates-prove.ts.md#interface-startProof) | function | ×1 | ×1 | Starts a proof of `branch`'s tip `commit` in `repo` whose worktree links `dependencies` (null: none); its runner pokes… | `packages/agent-factory/src/wave/gates-prove.ts:184-198` |
| [`tagPrefix`](wave/wave-record.ts.md#interface-tagPrefix) | function | ×1 | ×1 | A milestone's tag prefix: the tag up to and including its last `/`; a one-segment tag: "". | `packages/agent-factory/src/wave/wave-record.ts:74-76` |
| [`turnsTime`](wave/orchestrator-session.ts.md#interface-turnsTime) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/orchestrator-session.ts:110-112` |
| [`untoldContractChanges`](wave/wave-record.ts.md#interface-untoldContractChanges) | function | ×1 | ×1 | The contract changes no turn of the wave's orchestrator was told yet; never its own writes. | `packages/agent-factory/src/wave/wave-record.ts:508-514` |
| [`untoldMessages`](wave/wave-record.ts.md#interface-untoldMessages) | function | ×1 | ×1 | The supervisor's messages no turn of the orchestrator was told yet, each with the orchestrator's question it answers… | `packages/agent-factory/src/wave/wave-record.ts:473-485` |
| [`updateTask`](wave/wave-update.ts.md#interface-updateTask) | function | ×1 | ×1 | `tasks.update`: a pending task's change appended as one `update` event, a started task's body sent to its coder and… | `packages/agent-factory/src/wave/wave-update.ts:72-132` |
| [`usableProof`](wave/gates-prove.ts.md#interface-usableProof) | function | ×1 | ×1 | A passed, flaky or running proof of `commit`; null when there is none. | `packages/agent-factory/src/wave/gates-prove.ts:225-231` |
| [`validateTaskSpecs`](wave/wave-tasks.ts.md#interface-validateTaskSpecs) | function | ×1 | ×1 | Checks task specs a wave adds against the keys it has: an object each, unique key of `[A-Za-z0-9._-]+`, non-empty… | `packages/agent-factory/src/wave/wave-tasks.ts:139-167` |
| [`waitForTasks`](wave/wave-wait.ts.md#interface-waitForTasks) | function | ×1 | ×1 | Polls the watched tasks and waves until all rest, one needs attention, the deadline passes or nothing is watched. A… | `packages/agent-factory/src/wave/wave-wait.ts:41-74` |
| [`watchedIds`](wave/wave-wait.ts.md#interface-watchedIds) | function | ×1 | ×1 | The tasks and gate proofs `ids` name (an id no task has may be a proof's). | `packages/agent-factory/src/wave/wave-wait.ts:77-89` |
| [`watchedNothing`](wave/wave-wait.ts.md#interface-watchedNothing) | constant | ×1 | ×1 | What a wait of workspaces alone watches. | `packages/agent-factory/src/wave/wave-wait.ts:33` |
| [`watchedTag`](wave/wave-wait.ts.md#interface-watchedTag) | function | ×1 | ×1 | The tasks and waves under `tag`. | `packages/agent-factory/src/wave/wave-wait.ts:97-99` |
| [`watchedWave`](wave/wave-wait.ts.md#interface-watchedWave) | function | ×1 | ×1 | The wave `waveId` and its tasks. | `packages/agent-factory/src/wave/wave-wait.ts:92-94` |
| [`waveClosed`](wave/wave-record.ts.md#interface-waveClosed) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-record.ts:69` |
| [`waveNeedsAttention`](wave/wave-views.ts.md#interface-waveNeedsAttention) | function | ×1 | ×1 | It waits for the supervisor (invariant 8): resting `blocked` or interrupted, or stuck (building, whether or not its… | `packages/agent-factory/src/wave/wave-views.ts:123-125` |
| [`wavePath`](wave/wave-store.ts.md#interface-wavePath) | function | ×1 | ×2 |  | `packages/agent-factory/src/wave/wave-store.ts:63-65` |
| [`waveSlotDependencies`](wave/wave-store.ts.md#interface-waveSlotDependencies) | function | ×1 | ×1 | The `.deps` links of a wave's pi-slots: its declaration's dependencies as shared checkouts of its plan; undefined… | `packages/agent-factory/src/wave/wave-store.ts:318-321` |
| [`waveTable`](wave/wave-table.ts.md#interface-waveTable) | function | ×1 | ×1 | The wave `waveId`'s table: its kept one once final, else computed now. | `packages/agent-factory/src/wave/wave-table.ts:35-38` |
| [`waveTasksMerged`](wave/wave-record.ts.md#interface-waveTasksMerged) | constant | ×1 | ×1 | A wave whose tasks are all merged into its branch: a wave after it may start on its change (`afterLook`). | `packages/agent-factory/src/wave/wave-record.ts:71` |
| [`wavesDir`](wave/wave-store.ts.md#interface-wavesDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-store.ts:47-49` |
| [`withContractsLock`](wave/contracts.ts.md#interface-withContractsLock) | function | ×1 | ×1 | Runs `act` holding the contracts lock (waits for another holder up to `LOCK_WAIT_MS`). | `packages/agent-factory/src/wave/contracts.ts:276-278` |
| [`writePlanContract`](wave/contracts.ts.md#interface-writePlanContract) | function | ×1 | ×1 | The architect's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; no wave lists it. | `packages/agent-factory/src/wave/contracts.ts:504-506` |

**`listWaves`** · `packages/agent-factory/src/wave/wave-store.ts:280-290` · function · ×14 files · ×20 uses

```ts
export async function listWaves(filter: WaveFilter = {}): Promise<WaveFile[]>
```

The waves `filter` chooses (`WaveFilter`), oldest first; waves declared in the same millisecond by id (stable, not
their declaration order), never in the varying order the directories are read in. A wave whose link dangles is left out.

**`WaveFile`** · `packages/agent-factory/src/wave/wave-record.ts:207-211` · interface · ×13 files · ×30 uses

```ts
export interface WaveFile
```

**`waveFinal`** · `packages/agent-factory/src/wave/wave-record.ts:67` · constant · ×12 files · ×21 uses

```ts
export const waveFinal
```

**`planNameOf`** · `packages/agent-factory/src/wave/wave-store.ts:313-315` · function · ×11 files · ×18 uses

```ts
export function planNameOf(store: string): string
```

The plan name of a store `<repo dir>/<plan name>`.

**`lookWave`** · `packages/agent-factory/src/wave/wave-views.ts:170-230` · function · ×8 files · ×10 uses

```ts
export async function lookWave(id: string, all?: readonly WaveFile[], read: ListingReads = {}): Promise<WaveLook>
```

The wave `id` as clients see it: its fold, its tasks' states and usage, whether its runner lives, its agents and
runs. `all`: every wave, read already (else they are read); `read`: a listing's shared reads.

**`findWave`** · `packages/agent-factory/src/wave/wave-store.ts:462-471` · function · ×7 files · ×11 uses

```ts
export async function findWave(name: string): Promise<WaveFile>
```

The wave `name` names: its id or a unique prefix of it, else its tag (the newest wave carrying it that is not
cancelled, as `after` resolves one). An id prefix wins over a tag: only a name no id starts with reads every wave.

**`WaveFold`** · `packages/agent-factory/src/wave/wave-record.ts:238-282` · interface · ×6 files · ×27 uses

```ts
export interface WaveFold extends WaveDeclaration
```

Everything of a `WaveView` that needs no task state, and the last stage event's `detail`.

**`noteToSupervisor`** · `packages/agent-factory/src/wave/wave-store.ts:479-481` · function · ×5 files · ×10 uses

```ts
export async function noteToSupervisor(waveId: string, text: string, taskId: string | null, by?: "orchestrator" | "plan" | "plan_failed" | "retry", card?: FactoryCard, ask?: DecisionAsk): Promise<void>
```

The reviewer's `notify_supervisor`: one `note` event, which `notify.ts` turns into one notice to the wave's origin.

**`ProofView`** · `packages/agent-factory/src/wave/gates-prove.ts:60-70` · interface · ×4 files · ×7 uses

```ts
export interface ProofView extends ProofDeclaration
```

**`WaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:107-171` · type · ×4 files · ×12 uses

```ts
export type WaveEvent
```

One line after the declaration.

**`WaveLook`** · `packages/agent-factory/src/wave/wave-views.ts:134` · type · ×4 files · ×5 uses

```ts
export type WaveLook
```

A wave's view and the log it was folded from (a notice keys on it), its agents, when it left the queue and when it
reached its final stage. `orchestrator`: its session read once for the look, null before its first turn. `runs`: its
agents' runs and the unknown runs of tasks whose record is gone; `unknown`: the runs of unknown usage. `taskLooks`:
its started tasks' looks by key. `lastFacts`: the time of the last fact its records hold of each agent's run, by
handle (`waveLastFacts`); an agent without one is absent.

**`CONTRACT_DIR`** · `packages/agent-factory/src/wave/contracts.ts:32` · constant · ×3 files · ×3 uses

```ts
export const CONTRACT_DIR
```

**`EndedFold`** · `packages/agent-factory/src/wave/wave-record.ts:296` · type · ×3 files · ×8 uses

```ts
export type EndedFold
```

An ended wave's fold with its kept record.

**`ORCHESTRATOR_WAVE_ENV`** · `packages/agent-factory/src/wave/orchestrator.ts:73` · constant · ×3 files · ×4 uses

```ts
export const ORCHESTRATOR_WAVE_ENV
```

**`declareWave`** · `packages/agent-factory/src/wave/wave-declare.ts:118-198` · function · ×3 files · ×3 uses

```ts
export async function declareWave(params: WaveInput, { cwd, env, origin }: DeclareContext, planSteps: WavePlanSteps)
```

Declares a wave (`waves.start`) and pokes its runner; answers its view.

**`proofView`** · `packages/agent-factory/src/wave/gates-prove.ts:118-120` · function · ×3 files · ×3 uses

```ts
export async function proofView(id: string): Promise<ProofView>
```

**`readWave`** · `packages/agent-factory/src/wave/wave-store.ts:269-274` · function · ×3 files · ×4 uses

```ts
export async function readWave(id: string): Promise<WaveFile>
```

The wave's file. A missing wave is a `not_found` `FactoryError`; a log without its declaration an `Error` naming it.

**`taskView`** · `packages/agent-factory/src/wave/wave-views.ts:42-44` · function · ×3 files · ×7 uses

```ts
export async function taskView(record: TaskRecord): Promise<TaskView>
```

**`waveTaskViews`** · `packages/agent-factory/src/wave/wave-views.ts:71-95` · function · ×3 files · ×3 uses

```ts
export async function waveTaskViews(
  fold: WaveFold,
  read: ListingReads = {},
): Promise<{ states: TaskStates; looks: Map<string, TaskLook>; views: Map<string, TaskView>; spents: Map<string, Spent<State | "gates">["ms"]>; missing: WaveFold["tasks"] }>
```

The looks of the wave's started tasks by key (`taskLook`), with their views and wall time by state as maps of their
own. A started task whose record is gone (removed) counts as `cancelled`, it never finishes, and is listed in
`missing`: its agent's usage is unknown.

**`ContractChange`** · `packages/agent-factory/src/wave/contracts.ts:178-187` · type · ×2 files · ×3 uses

```ts
export type ContractChange
```

One changed part of a contract: a whole fact or document, or the lines of it that differ.

**`ListingReads`** · `packages/agent-factory/src/wave/wave-views.ts:64` · type · ×2 files · ×2 uses

```ts
export type ListingReads
```

What a listing reads once for all its waves: every task record by id.

**`MessageSender`** · `packages/agent-factory/src/wave/wave-task-steps.ts:197` · type · ×2 files · ×2 uses

```ts
export type MessageSender
```

Who sent a task a message: the orchestrator through its `factory` tool, the supervisor through any other call.

**`ORCHESTRATOR_PLAN_ENV`** · `packages/agent-factory/src/wave/orchestrator.ts:72` · constant · ×2 files · ×3 uses

```ts
export const ORCHESTRATOR_PLAN_ENV
```

**`ORCHESTRATOR_QUESTION_TASK_ENV`** · `packages/agent-factory/src/wave/orchestrator.ts:75` · constant · ×2 files · ×2 uses

```ts
export const ORCHESTRATOR_QUESTION_TASK_ENV
```

The task whose coder's question the orchestrator's turn answers: its `ask_supervisor` passes that question on.

**`ORCHESTRATOR_WORKTREE_ENV`** · `packages/agent-factory/src/wave/orchestrator.ts:76` · constant · ×2 files · ×2 uses

```ts
export const ORCHESTRATOR_WORKTREE_ENV
```

**`OrchestrationClosing`** · `packages/agent-factory/src/wave/orchestrator.ts:85-93` · type · ×2 files · ×3 uses

```ts
export type OrchestrationClosing
```

The orchestrator's closing of a wave, restated in full by every `orchestration_done`.

**`OwnerNoteSection`** · `packages/agent-factory/src/wave/wave-record.ts:102` · type · ×2 files · ×4 uses

```ts
export type OwnerNoteSection
```

The owner-notes section an orchestrator's entry marked `owner` goes to: owner_changes, deviations, limits, follow_ups in turn.

**`WaveTaskReview`** · `packages/agent-factory/src/wave/wave-record.ts:93` · type · ×2 files · ×2 uses

```ts
export type WaveTaskReview
```

One review of a task of a wave (`review-each.ts`): `key`/`taskId` the task, `round` the task's round
judged, `tree` the worktree's tree it judged on `base` (the next review's diff starts there while the base stays),
`contracts` the hash of the contracts' text in its prompt (null: none), `change` the patch id of `tree` against
`base`: a later round with the same change takes an approval over unreviewed.

**`appendWaveEvents`** · `packages/agent-factory/src/wave/wave-store.ts:231-246` · function · ×2 files · ×2 uses

```ts
export async function appendWaveEvents(id: string, events: NewWaveEvent[] | ((fold: WaveFold) => NewWaveEvent[] | null | Promise<NewWaveEvent[] | null>)): Promise<WaveEvent[] | null>
```

Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold
read under that lock (a compare-and-append): it returns the events, or null to append nothing; it may throw, and it
never appends to the same wave (it would wait on the lock it runs inside). Returns the events as written, null when
the function returned null.

**`baseProof`** · `packages/agent-factory/src/wave/gates-prove.ts:212-215` · function · ×2 files · ×2 uses

```ts
export async function baseProof(repo: string, branch: string, commit: string, origin: string | null, dependencies: SlotDependencies | null, env: RunnerEnv): Promise<string | null>
```

The proof the tasks of a wave on `commit` wait for, null when the tip is known green without one: it has no
`merge_gates`, or a wave's merge produced it. A passed, flaky or running proof of the tip is reused, else one starts
with `dependencies` linked into its worktree (null: none).

**`byStarted`** · `packages/agent-factory/src/wave/wave-views.ts:162-164` · function · ×2 files · ×2 uses

```ts
export function byStarted<Row extends AgentRow>(rows: Row[]): Row[]
```

**`commitSubjects`** · `packages/agent-factory/src/wave/wave-fixes.ts:106-111` · function · ×2 files · ×3 uses

```ts
export async function commitSubjects(repo: string, base: string, tip: string, files: readonly string[]): Promise<string>
```

The subjects of `base..tip`'s commits on `files` as bullets, at most `SUBJECTS_SHOWN`.

**`findTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:51-55` · function · ×2 files · ×6 uses

```ts
export async function findTask(id: string): Promise<TaskRecord>
```

The task whose id is `id` or starts with it; a wave's pending task is refused.

**`findTaskOrPending`** · `packages/agent-factory/src/wave/wave-task-steps.ts:34-46` · function · ×2 files · ×3 uses

```ts
export async function findTaskOrPending(id: string): Promise<TaskRecord | PendingWaveTask>
```

The task whose id is `id` or starts with it: its record, else the first such pending task of the waves.

**`handOver`** · `packages/agent-factory/src/wave/wave-update.ts:255-280` · function · ×2 files · ×2 uses

```ts
export async function handOver(waveId: string, fromTaskId: string, key: string, text: string): Promise<string>
```

A coder's handover (`factory_note`) from its task `fromTaskId` to the task `key` of the same wave: appended to its
`change` (a structured task) or `request` (a text task) while pending, sent as a message while it lives, told to the supervisor (a `note` event) once it ended.

**`isPending`** · `packages/agent-factory/src/wave/wave-task-steps.ts:48` · constant · ×2 files · ×3 uses

```ts
export const isPending
```

**`isWavesAddCall`** · `packages/agent-factory/src/wave/orchestrator-session.ts:26` · constant · ×2 files · ×2 uses

```ts
export const isWavesAddCall
```

An orchestrator's `factory` call adding tasks to its wave (`waves.add`).

**`pokeWave`** · `packages/agent-factory/src/wave/wave-store.ts:101-114` · function · ×2 files · ×2 uses

```ts
export async function pokeWave(id: string, env: RunnerEnv = process.env): Promise<boolean>
```

Makes the wave's runner look at the wave: the marker, then a new runner with `env` (default `process.env`) unless a
live one holds the wave's lock. Resolves with true when it started a runner.

**`redProof`** · `packages/agent-factory/src/wave/gates-prove.ts:249-253` · function · ×2 files · ×2 uses

```ts
export async function redProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo` while no proof of it passed or runs (`baseProof` would start one).

**`scoutAgentRow`** · `packages/agent-factory/src/wave/wave-views.ts:321-327` · function · ×2 files · ×3 uses

```ts
export function scoutAgentRow({ view, usage, context, firstTurn, sessionIds }: ScoutRead, place: RunPlace, tag: string | null): AgentRow
```

**`startLoneTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:282-296` · function · ×2 files · ×2 uses

```ts
export async function startLoneTask({
  cwd,
  target: givenTarget,
  ...input
}: Omit<LaunchInput, "target" | "beforeRecord"> & { overrides: StoredSettings; cwd: string | undefined; target?: string }): Promise<TaskView>
```

A task outside a wave launched on `target`, by default the branch checked out in `cwd` (`tasks.start`), once its
models are available; answers its view.

**`stopWaveRunners`** · `packages/agent-factory/src/wave/wave-store.ts:132-134` · function · ×2 files · ×2 uses

```ts
export function stopWaveRunners(id: string): Promise<void>
```

Ends the wave's runners (SIGTERM: the runner cancels its commands and lets the lock go).

**`storeDependencies`** · `packages/agent-factory/src/wave/wave-store.ts:324-328` · function · ×2 files · ×2 uses

```ts
export async function storeDependencies(store: string): Promise<WaveDependency[]>
```

The plan store's dependencies: those of its most recently declared wave that has any; [] when none has.

**`taskWave`** · `packages/agent-factory/src/wave/wave-views.ts:30-40` · function · ×2 files · ×2 uses

```ts
export async function taskWave(record: TaskRecord, known?: WaveFold): Promise<TaskWave>
```

What the task's view reads of its wave (`TaskWave`): null outside one, `removed` when its wave is gone. `known`: the
fold the caller read already (`waveTaskViews`).

**`updateWave`** · `packages/agent-factory/src/wave/wave-update.ts:193-236` · function · ×2 files · ×2 uses

```ts
export async function updateWave(update: WaveUpdate, env: RunnerEnv | undefined, planSteps: Pick<WavePlanSteps, "requireSpecifications">): Promise<{ wave: WaveView; changed: boolean }>
```

`waves.update`: title, request, goal and `after` checked and appended under the log lock as one `update` event.

**`waveContractName`** · `packages/agent-factory/src/wave/contracts.ts:491-493` · function · ×2 files · ×2 uses

```ts
export function waveContractName(tag: string): string
```

The contract of the wave's own decisions and file ownership: `wave-` + its tag in the contract alphabet.

**`writeWaveContract`** · `packages/agent-factory/src/wave/contracts.ts:496-501` · function · ×2 files · ×2 uses

```ts
export async function writeWaveContract(waveId: string, plan: string, name: string, op: unknown): Promise<AppliedContract>
```

The orchestrator's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; the wave lists it from then on.

**`FactoryToolCall`** · `packages/agent-factory/src/wave/wave-process.ts:50` · type · ×1 files · ×2 uses

```ts
export type FactoryToolCall
```

The `factory` tool (`callFactoryTool`) called as the supervisor by the wave's modules (plan stage: `plans.finish`,
`plans.get`): the runner entry hands it to them, actions/ lies above wave.

**`FoldedTask`** · `packages/agent-factory/src/wave/wave-record.ts:217-235` · type · ×1 files · ×1 uses

```ts
export type FoldedTask
```

A wave's task as the log knows it: `started` and `sessionId` set by the `task` event that started it. `dropped`: never
started, and a later `tasks` event dropped it (it could never start, or `tasks.cancel` cancelled it pending); it counts as cancelled.

**`NewWaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:205` · type · ×1 files · ×4 uses

```ts
export type NewWaveEvent
```

An event to append; `at` defaults to now.

**`ORCHESTRATION_DONE_TOOL`** · `packages/agent-factory/src/wave/orchestrator.ts:71` · constant · ×1 files · ×6 uses

```ts
export const ORCHESTRATION_DONE_TOOL
```

**`OwnerNote`** · `packages/agent-factory/src/wave/wave-record.ts:104` · type · ×1 files · ×1 uses

```ts
export type OwnerNote
```

An entry of a wave's closing that the owner sees, uses or must decide.

**`Promotion`** · `packages/agent-factory/src/wave/release-promotion.ts:31-44` · interface · ×1 files · ×2 uses

```ts
export interface Promotion
```

**`RECENT_WAVES_MS`** · `packages/agent-factory/src/wave/wave-store.ts:144` · constant · ×1 files · ×1 uses

```ts
export const RECENT_WAVES_MS
```

How long a final wave, from its last write, stays in the default listing and in its repository's index.

**`ReleaseStatus`** · `packages/agent-factory/src/wave/release-promotion.ts:46-62` · interface · ×1 files · ×2 uses

```ts
export interface ReleaseStatus
```

**`RunPlace`** · `packages/agent-factory/src/wave/wave-views.ts:155` · type · ×1 files · ×2 uses

```ts
export type RunPlace
```

Where a run belongs (contract wave-metrics-specification-39/runs).

**`WatchedWorkspaces`** · `packages/agent-factory/src/wave/wave-wait.ts:27` · type · ×1 files · ×1 uses

```ts
export type WatchedWorkspaces
```

The workspaces (exact ids) a `tasks.wait` watches, and the reader of their current view.

**`WaveDecision`** · `packages/agent-factory/src/wave/contracts.ts:41` · type · ×1 files · ×3 uses

```ts
export type WaveDecision
```

One decision of a wave's contract fact `decisions`, with the reason a later reader needs not to undo it.

**`WaveOrchestrator`** · `packages/agent-factory/src/wave/orchestrator-session.ts:87` · type · ×1 files · ×1 uses

```ts
export type WaveOrchestrator
```

A wave's orchestrator session as read once per look: its turns, its summary, its running turn's subject, the questions its
turns answered, its last recorded launch. Subjects come from the turns recorded by the wave's launches.

**`WavePlanSteps`** · `packages/agent-factory/src/wave/wave-declare.ts:108-115` · type · ×1 files · ×1 uses

```ts
export type WavePlanSteps
```

The plan steps of declaring or updating a plan's wave (`WAVE_PLAN_STEPS` in `plan-store.ts`), run where its checks reach them.

**`addWaveTasks`** · `packages/agent-factory/src/wave/wave-declare.ts:201-243` · function · ×1 files · ×1 uses

```ts
export async function addWaveTasks(waveId: string, tasks: unknown[], env: RunnerEnv | undefined)
```

Adds `tasks` (`waves.add`'s, unchecked specs) to the wave `waveId` names and pokes its runner; answers its view.

**`agentRow`** · `packages/agent-factory/src/wave/wave-views.ts:145-149` · function · ×1 files · ×1 uses

```ts
export function agentRow(handle: string, caller: CallerPart, sessions: SessionPart): AgentRow
```

The one row builder of every agent, its run (`AgentRun`, contract `metrics`) included: `handle` (`<type>:<id>`, the
handle of its agent records) names it and its type; `cacheHit` from its usage.

**`appendWaveSync`** · `packages/agent-factory/src/wave/wave-store.ts:259-261` · function · ×1 files · ×1 uses

```ts
export async function appendWaveSync(waveId: string, sync: WaveSync): Promise<void>
```

**`applyContract`** · `packages/agent-factory/src/wave/contracts.ts:451-468` · function · ×1 files · ×1 uses

```ts
export async function applyContract(plan: string, name: string, op: unknown, author: { by?: string; orchestrator?: string }): Promise<AppliedContract>
```

`contracts.apply`: one memory-store op on one fact of the contract `name` of the store `plan`, under the contracts
lock; a contract the store lacks is created. The waves listing it are told (`reportContractChange`).

**`awaitsRuling`** · `packages/agent-factory/src/wave/wave-record.ts:177-180` · function · ×1 files · ×1 uses

```ts
export function awaitsRuling(events: readonly WaveEvent[], key: string | null, since: string): boolean
```

Whether the orchestrator of an orchestrated wave rules on the block of task `key` (null: the rejection) since `since`.

**`awaitsWaveRuling`** · `packages/agent-factory/src/wave/wave-record.ts:188-196` · function · ×1 files · ×1 uses

```ts
export function awaitsWaveRuling(stage: WaveStage, isOrchestrated: boolean, events: readonly WaveEvent[]): boolean
```

Whether an orchestrated wave still awaits its orchestrator's ruling on the wave: its rejection, or its own suites
failing (blocked `gates` right after a failed `gate` event). A failed gate proof blocks `building` with no `gate`
event before its stage event and stays the supervisor's, as does `infra`.

**`cancelCheckedTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:260-263` · function · ×1 files · ×1 uses

```ts
export async function cancelCheckedTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<void>
```

`tasks.cancel` of a started task: its refusal, else cancelled.

**`cancelPendingWaveTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:69-86` · function · ×1 files · ×1 uses

```ts
export async function cancelPendingWaveTask({ key, wave }: PendingWaveTask, env: RunnerEnv | undefined): Promise<PendingCancel>
```

Drops a wave's pending task in one compare-and-append: a `tasks` event with it `dropped`, and an `update` per task
whose `after` names it, without that key, so they can start instead of being stranded. Then pokes the wave.

**`cancelWave`** · `packages/agent-factory/src/wave/wave-cancel.ts:25-42` · function · ×1 files · ×1 uses

```ts
export async function cancelWave(waveId: string, env: RunnerEnv | undefined): Promise<{ wave: WaveView }>
```

**`coderRow`** · `packages/agent-factory/src/wave/wave-views.ts:315-319` · function · ×1 files · ×1 uses

```ts
export function coderRow(key: string, { view, ownUsage, firstTurnUsage, spent }: TaskLook, place: RunPlace, tag: string | null): AgentRow
```

A started task's agent (coder or documenter), named by its key: its own usage and its time in state `running`.

**`computeWaveTable`** · `packages/agent-factory/src/wave/wave-table.ts:52-81` · function · ×1 files · ×1 uses

```ts
export async function computeWaveTable(look: WaveLook): Promise<WaveTable>
```

The table of the wave as `look` shows it, computed now.

**`contractCheck`** · `packages/agent-factory/src/wave/contracts.ts:341-372` · function · ×1 files · ×1 uses

```ts
export async function contractCheck(sessionId: string): Promise<string | null>
```

The task runner's look before a coder turn of the task in session `sessionId`: the follow-ups left on its record and
one per contract whose stamp differs from the store's now (the facts that differ, their old text not known). Stores
the new stamps and clears the notes. Null when nothing changed or the task has no contracts.

**`contractKind`** · `packages/agent-factory/src/wave/contracts.ts:72-75` · function · ×1 files · ×1 uses

```ts
export async function contractKind(store: string, name: string): Promise<"facts" | "document" | null>
```

Whether the contract `name` is a directory of facts, one document, or does not exist (null).

**`contractsByStability`** · `packages/agent-factory/src/wave/contracts.ts:134-140` · function · ×1 files · ×1 uses

```ts
export function contractsByStability(names: readonly string[]): string[]
```

The plan's contracts by name, then the wave contracts by name: a wave's own contract changes during the wave, and
name order renders the same bytes for the same contracts (the prompt cache).

**`decisionsFactText`** · `packages/agent-factory/src/wave/contracts.ts:47-51` · function · ×1 files · ×1 uses

```ts
export function decisionsFactText(entries: readonly WaveDecision[]): string
```

The text of a wave contract's `decisions` fact: `- <decision>` then `  Why: <reason>` per entry.

**`decisionsOfFact`** · `packages/agent-factory/src/wave/contracts.ts:54-57` · function · ×1 files · ×1 uses

```ts
export function decisionsOfFact(text: string): string[]
```

The decision texts of a `decisions` fact written by `decisionsFactText`, without their reasons.

**`failingProof`** · `packages/agent-factory/src/wave/gates-prove.ts:244-246` · function · ×1 files · ×1 uses

```ts
export async function failingProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo`, if one ended.

**`isAnsweredAt`** · `packages/agent-factory/src/wave/wave-record.ts:491` · constant · ×1 files · ×1 uses

```ts
export const isAnsweredAt
```

Whether a `message` event follows the event at `index`.

**`isRoundsBlock`** · `packages/agent-factory/src/wave/wave-record.ts:199-201` · function · ×1 files · ×1 uses

```ts
export function isRoundsBlock(task: { state: State | null; reason: string | null; running: boolean; interrupted: boolean }): boolean
```

A wave task's block its orchestrator rules on: its rounds used up (`max_rounds: <gates or review>`) or stopped at the output limit (`output limit`), its runner gone.

**`keptOf`** · `packages/agent-factory/src/wave/wave-kept.ts:17-22` · function · ×1 files · ×1 uses

```ts
export async function keptOf(look: WaveLook): Promise<Kept>
```

The kept record of a final wave from its look: its runs and its tasks' facts, exactly what the look computed, and its table.

**`listedTasks`** · `packages/agent-factory/src/wave/wave-views.ts:50-58` · function · ×1 files · ×1 uses

```ts
export async function listedTasks(records: readonly TaskRecord[]): Promise<ListedTask[]>
```

The listed views of `records`, each wave read once however many of its tasks are listed.

**`liveWaveRunners`** · `packages/agent-factory/src/wave/wave-store.ts:126-129` · function · ×1 files · ×1 uses

```ts
export async function liveWaveRunners(id: string): Promise<number[]>
```

The wave's live runner: the holder of its lock (`lockRunner`), named by the wave id; as a list.

**`messageOrchestrator`** · `packages/agent-factory/src/wave/wave-message.ts:25-43` · function · ×1 files · ×1 uses

```ts
export async function messageOrchestrator(waveId: string, message: string, env: RunnerEnv | undefined): Promise<{ wave: WaveView; question: string | null }>
```

**`messageTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:205-210` · function · ×1 files · ×1 uses

```ts
export async function messageTask(record: TaskRecord, text: string, env: RunnerEnv | undefined, sender?: MessageSender): Promise<void>
```

`tasks.message`: the checks, then the text delivered (a resting task: through a new runner that takes the task lock;
a live runner: handed to it and seen delivered), then its wave poked. `sender` absent: the factory's own delivery.

**`milestoneEnded`** · `packages/agent-factory/src/wave/wave-record.ts:79-81` · function · ×1 files · ×1 uses

```ts
export function milestoneEnded(stages: readonly WaveStage[]): boolean
```

Whether a milestone with its waves at `stages` has ended: every one final and one merged (a milestone with nothing merged was given up).

**`namedTaskId`** · `packages/agent-factory/src/wave/wave-task-steps.ts:104-110` · function · ×1 files · ×6 uses

```ts
export async function namedTaskId({ id, wave, key }: TaskName, action: string): Promise<string>
```

The id of the task `name` names, exactly one way; a name its wave lacks is `not_found`.

**`needsProof`** · `packages/agent-factory/src/wave/gates-prove.ts:218-222` · function · ×1 files · ×1 uses

```ts
export async function needsProof(repo: string, commit: string): Promise<boolean>
```

Whether only a proof tells that `commit` is green: it has `merge_gates` and no wave's merge produced it.

**`onlyAdds`** · `packages/agent-factory/src/wave/contracts.ts:271-273` · function · ×1 files · ×1 uses

```ts
export function onlyAdds(changes: readonly ContractChange[]): boolean
```

Whether every change only adds text (a change whose old text is not known is no addition).

**`openOrchestratorQuestionIndex`** · `packages/agent-factory/src/wave/wave-record.ts:494-497` · function · ×1 files · ×1 uses

```ts
export function openOrchestratorQuestionIndex(events: readonly { kind: string }[]): number
```

The index of the orchestrator's last own question that no `message` event follows; -1 when none.

**`orchestratorHome`** · `packages/agent-factory/src/wave/orchestrator.ts:80-82` · function · ×1 files · ×1 uses

```ts
export function orchestratorHome(waveId: string): { dir: string; sessionId: string }
```

The session directory (brief, turn lock) and the session id of the orchestrator of wave `waveId`, beside the wave's reviews; the id holds the wave, so `findSession` finds this wave's session.

**`orchestratorTurnAt`** · `packages/agent-factory/src/wave/wave-record.ts:466-470` · function · ×1 files · ×1 uses

```ts
export function orchestratorTurnAt(events: readonly WaveEvent[], at: string): OrchestratorTurn | null
```

The turn recorded by the wave's latest orchestrator launch at or before `at`; null: none, or one launched without a turn.

**`pokeWaveRunner`** · `packages/agent-factory/src/wave/wave-store.ts:117-123` · function · ×1 files · ×1 uses

```ts
export async function pokeWaveRunner(id: string, env?: RunnerEnv): Promise<void>
```

Pokes the wave's runner; a runner that cannot start is `failed`.

**`proofRests`** · `packages/agent-factory/src/wave/gates-prove.ts:155-157` · function · ×1 files · ×1 uses

```ts
export function proofRests(view: ProofView): boolean
```

It ends no more by itself: ended, or interrupted.

**`proofsDir`** · `packages/agent-factory/src/wave/gates-prove.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function proofsDir(): string
```

**`proofsOf`** · `packages/agent-factory/src/wave/gates-prove.ts:165-167` · function · ×1 files · ×1 uses

```ts
export async function proofsOf(origin: string): Promise<ProofView[]>
```

The views of the proofs Pi session `origin` declared.

**`proveBranch`** · `packages/agent-factory/src/wave/gates-prove.ts:201-205` · function · ×1 files · ×1 uses

```ts
export async function proveBranch(repo: string, branch: string, origin: string | null, env: RunnerEnv): Promise<ProofView>
```

`gates.prove`: a proof of `branch`'s tip in `repo` started; answers its view.

**`queueMessage`** · `packages/agent-factory/src/wave/wave-task-steps.ts:225-240` · function · ×1 files · ×1 uses

```ts
export async function queueMessage({ key, wave }: PendingWaveTask, text: string, env: RunnerEnv | undefined, sender: MessageSender): Promise<QueuedMessage>
```

`tasks.message` to a wave's pending task: an `update` event holding the message with its sender line, which
`startWaveTasks` delivers once the task started; a supervisor's is also a wave `message` its orchestrator is told.

**`readContract`** · `packages/agent-factory/src/wave/contracts.ts:98-119` · function · ×1 files · ×1 uses

```ts
export async function readContract(store: string, name: string, withIds = false): Promise<ContractFacts>
```

The facts of the contract `name` (path -> text); an empty map when it does not exist, an error when it cannot be read.

**`readWaveFolds`** · `packages/agent-factory/src/wave/wave-store.ts:354-360` · function · ×1 files · ×1 uses

```ts
export async function readWaveFolds(): Promise<WaveFold[]>
```

The kept fold of every wave linked from `wavesDir()`: one read of its kept fold each while current. A dangling link is left out.

**`readWaveSyncs`** · `packages/agent-factory/src/wave/wave-store.ts:264-266` · function · ×1 files · ×1 uses

```ts
export async function readWaveSyncs(waveId: string): Promise<WaveSync[]>
```

Oldest first; [] when none.

**`releaseStatus`** · `packages/agent-factory/src/wave/release-promotion.ts:119-144` · function · ×1 files · ×1 uses

```ts
export async function releaseStatus(repo: string): Promise<ReleaseStatus>
```

The current release against master's head of the factory's repository `repo`.

**`removeTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:266-276` · function · ×1 files · ×1 uses

```ts
export async function removeTask(record: TaskRecord, force: boolean): Promise<{ removed: string; dropped: string | null }>
```

`tasks.remove`: its branch and record deleted under the task lock; `dropped` what `force` dropped, or null.

**`removeWaveWithTasks`** · `packages/agent-factory/src/wave/wave-remove.ts:25-82` · function · ×1 files · ×1 uses

```ts
export async function removeWaveWithTasks(waveId: string, force: boolean): Promise<{ removed: string }>
```

**`retryTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:253-257` · function · ×1 files · ×1 uses

```ts
export async function retryTask(record: TaskRecord, message: string | undefined, env: RunnerEnv | undefined, sender: MessageSender): Promise<void>
```

`tasks.retry`: the checked retry, then `message` sent as `tasks.message` sends it, else its wave poked.

**`retryWave`** · `packages/agent-factory/src/wave/wave-retry.ts:41-86` · function · ×1 files · ×1 uses

```ts
export async function retryWave(waveId: string, env: RunnerEnv | undefined, retryBase: RetryBase): Promise<RetryResult>
```

**`scoutCallerOf`** · `packages/agent-factory/src/wave/scout-caller.ts:30-41` · function · ×1 files · ×1 uses

```ts
export async function scoutCallerOf(dir: string, origin: string | undefined): Promise<{ caller: AgentCaller; plan: string | null; waveOverrides: WaveOverrides | null }>
```

The caller of a scout started in `dir` (a real path), the store of its plan and the overrides of the wave whose models it runs on.

**`sessionPart`** · `packages/agent-factory/src/wave/wave-views.ts:152` · constant · ×1 files · ×1 uses

```ts
export const sessionPart
```

What a row takes from a session file it has: its own calls, a session without a call has zero usage.

**`startPromotion`** · `packages/agent-factory/src/wave/release-promotion.ts:156-169` · function · ×1 files · ×1 uses

```ts
export async function startPromotion(repo: string, env: RunnerEnv): Promise<Promotion>
```

`release.promote`: starts the promotion of master's head of `repo`; answers it running.

**`startProof`** · `packages/agent-factory/src/wave/gates-prove.ts:184-198` · function · ×1 files · ×1 uses

```ts
export async function startProof(repo: string, branch: string, commit: string, origin: string | null, dependencies: SlotDependencies | null, env: RunnerEnv, id: string = crypto.randomUUID()): Promise<string>
```

Starts a proof of `branch`'s tip `commit` in `repo` whose worktree links `dependencies` (null: none); its runner pokes
the waves waiting for it when it ends. A caller that names the proof before it starts gives its `id`.

**`tagPrefix`** · `packages/agent-factory/src/wave/wave-record.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function tagPrefix(tag: string): string
```

A milestone's tag prefix: the tag up to and including its last `/`; a one-segment tag: "".

**`turnsTime`** · `packages/agent-factory/src/wave/orchestrator-session.ts:110-112` · function · ×1 files · ×1 uses

```ts
export function turnsTime(turns: SessionTurn[]): number
```

**`untoldContractChanges`** · `packages/agent-factory/src/wave/wave-record.ts:508-514` · function · ×1 files · ×1 uses

```ts
export function untoldContractChanges(events: readonly WaveEvent[], waveId: string): Extract<WaveEvent, { kind: "contract" }>[]
```

The contract changes no turn of the wave's orchestrator was told yet; never its own writes.

**`untoldMessages`** · `packages/agent-factory/src/wave/wave-record.ts:473-485` · function · ×1 files · ×1 uses

```ts
export function untoldMessages(events: readonly WaveEvent[]): { at: string; text: string; question: string | null }[]
```

The supervisor's messages no turn of the orchestrator was told yet, each with the orchestrator's question it answers (null: none).

**`updateTask`** · `packages/agent-factory/src/wave/wave-update.ts:72-132` · function · ×1 files · ×1 uses

```ts
export async function updateTask(update: TaskUpdate, env?: RunnerEnv): Promise<TaskUpdated>
```

`tasks.update`: a pending task's change appended as one `update` event, a started task's body sent to its coder and stored.

**`usableProof`** · `packages/agent-factory/src/wave/gates-prove.ts:225-231` · function · ×1 files · ×1 uses

```ts
export async function usableProof(repo: string, commit: string): Promise<string | null>
```

A passed, flaky or running proof of `commit`; null when there is none.

**`validateTaskSpecs`** · `packages/agent-factory/src/wave/wave-tasks.ts:139-167` · function · ×1 files · ×1 uses

```ts
export function validateTaskSpecs(raw: unknown, existing: readonly { key: string; after?: readonly string[] }[] = []): WaveTaskEntry[]
```

Checks task specs a wave adds against the keys it has: an object each, unique key of `[A-Za-z0-9._-]+`, non-empty
title, a body (`checkTaskBody`), `after` naming keys of the wave (existing or added), no cycle, `model` one of `WAVE_TIERS` when
given (never a concrete model: the wave's settings name those). Gives each a new task id. Throws a `FactoryError` `invalid`.

**`waitForTasks`** · `packages/agent-factory/src/wave/wave-wait.ts:41-74` · function · ×1 files · ×1 uses

```ts
export async function waitForTasks(watched: Watched, timeoutMs: number, signal: AbortSignal | undefined, workspaces?: WatchedWorkspaces): Promise<WaitAnswer>
```

Polls the watched tasks and waves until all rest, one needs attention, the deadline passes or nothing is watched.
A cancelled task of a watched wave needs no attention: it left the wave, which goes on without it.

**`watchedIds`** · `packages/agent-factory/src/wave/wave-wait.ts:77-89` · function · ×1 files · ×1 uses

```ts
export async function watchedIds(ids: readonly string[]): Promise<Watched>
```

The tasks and gate proofs `ids` name (an id no task has may be a proof's).

**`watchedNothing`** · `packages/agent-factory/src/wave/wave-wait.ts:33` · constant · ×1 files · ×1 uses

```ts
export const watchedNothing: Watched
```

What a wait of workspaces alone watches.

**`watchedTag`** · `packages/agent-factory/src/wave/wave-wait.ts:97-99` · function · ×1 files · ×1 uses

```ts
export function watchedTag(tag: string): Watched
```

The tasks and waves under `tag`.

**`watchedWave`** · `packages/agent-factory/src/wave/wave-wait.ts:92-94` · function · ×1 files · ×1 uses

```ts
export function watchedWave(waveId: string): Watched
```

The wave `waveId` and its tasks.

**`waveClosed`** · `packages/agent-factory/src/wave/wave-record.ts:69` · constant · ×1 files · ×1 uses

```ts
export const waveClosed
```

**`waveNeedsAttention`** · `packages/agent-factory/src/wave/wave-views.ts:123-125` · function · ×1 files · ×1 uses

```ts
export function waveNeedsAttention(look: { view: WaveView }): boolean
```

It waits for the supervisor (invariant 8): resting `blocked` or interrupted, or stuck
(building, whether or not its runner has rested yet, or queued after a cancelled wave).

**`wavePath`** · `packages/agent-factory/src/wave/wave-store.ts:63-65` · function · ×1 files · ×2 uses

```ts
export function wavePath(id: string): string
```

**`waveSlotDependencies`** · `packages/agent-factory/src/wave/wave-store.ts:318-321` · function · ×1 files · ×1 uses

```ts
export function waveSlotDependencies(wave: Pick<WaveDeclaration, "plan" | "dependencies">): SlotDependencies | undefined
```

The `.deps` links of a wave's pi-slots: its declaration's dependencies as shared checkouts of its plan; undefined without a plan.

**`waveTable`** · `packages/agent-factory/src/wave/wave-table.ts:35-38` · function · ×1 files · ×1 uses

```ts
export async function waveTable(waveId: string): Promise<WaveTable>
```

The wave `waveId`'s table: its kept one once final, else computed now.

**`waveTasksMerged`** · `packages/agent-factory/src/wave/wave-record.ts:71` · constant · ×1 files · ×1 uses

```ts
export const waveTasksMerged
```

A wave whose tasks are all merged into its branch: a wave after it may start on its change (`afterLook`).

**`wavesDir`** · `packages/agent-factory/src/wave/wave-store.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function wavesDir(): string
```

**`withContractsLock`** · `packages/agent-factory/src/wave/contracts.ts:276-278` · function · ×1 files · ×1 uses

```ts
export async function withContractsLock<T>(act: () => Promise<T>): Promise<T>
```

Runs `act` holding the contracts lock (waits for another holder up to `LOCK_WAIT_MS`).

**`writePlanContract`** · `packages/agent-factory/src/wave/contracts.ts:504-506` · function · ×1 files · ×1 uses

```ts
export async function writePlanContract(plan: string, name: string, op: unknown): Promise<AppliedContract>
```

The architect's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; no wave lists it.
