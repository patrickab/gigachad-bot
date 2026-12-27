# `packages/agent-factory/src/answers.ts`

Defines the data types of the factory's published answers: tasks, waves, plans, brainstorms, insights, releases.

Clients such as gigachad-bot read these answers and need their types without pulling in the factory's code. The factory's own modules import the same definitions from here, so both sides share one vocabulary for tasks, waves (groups of tasks landed together), plans, agents and their costs. It also holds the rule for task and wave titles, so a client can check a title before it sends it.

Provides:
- One type definition per published answer, shared by the factory's modules and outside clients, the task view, timeline, release status and resolved settings among them
- The data of each kind of timeline entry, which is also what the factory's task session entries of that kind hold
- The version number of the versioned answers, by which a client recognises a break
- The closed lists of states, task actions, roles, model tiers and event kinds, several as runtime constants
- The closed lists of why a wave's orchestrator was woken and of how much of a change a review judged
- The names of the parts a wave listing can be asked for
- The one pattern of a conventional commit subject, which the factory requires of a task or wave title
- The list of brainstorm item fields a slim answer leaves out, as a runtime constant

Invariants:
- It imports nothing, so a client type-checks it without Bun, node or Pi types
- A removed or retyped key path of an answer raises its version; answer-shapes.json holds the committed shapes
- A break of brainstorm.get raises waves.list too, which nests it
- In the insights answer an unknown cost or wall time is null, not 0; a role's token and call counts read 0 when its agents have no session figures

Facts:
- The frontend's parser tables in lib/domain/factoryAnswers.ts must name every key of the types they check: a new field fails the frontend's type check until added there
- A review's `scope` is absent in records written before scopes were, which means unknown
- answers.test.ts checks real task, timeline, settings and release answers against these types, unpublished fields included
- The timeline's data is read from the session log unchecked, so entries an older factory wrote can lack fields or hold values the types no longer list
- The short parts of waves.list have no sample and no committed shape of their own
- The title pattern sets no length limit
- The answer of workspaces.get carries no `version` field although it is versioned; workspaces.list carries that version
- The answer of map.agentView has no version, although the header comment says each answer carries one
- An answer without a version counts as version 1
- A workspace's `landed` state is not its last change when the repository has `merge_gates`: the full gates on the landed commit move on after it
- A wave's parts of time can exceed its total because parallel tasks sum; the `parts` of a wave's runtime breakdown in insights count every instant once
- `Usage.input` is uncached input only; cache reads and writes are counted beside it
- A work graph node carries `waitingFor` only for a waiting wave or task that waits for no `after` link
- A slim `brainstorm.get` answer carries the version of the whole one; `brainstorm.details` has its own
- The `summary`, `measures` and `comparison` of the insights answer are absent in the answer of an older release; `comparison` is null without a split

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imported by

- [`factory/preview_sample_plan.ts`](../../../factory/preview_sample_plan.ts.md)
- [`packages/agent-factory/scripts/compare-ways.ts`](../scripts/compare-ways.ts.md)
- [`packages/agent-factory/src/actions/action.ts`](actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-contexts.ts`](actions/actions-contexts.ts.md)
- [`packages/agent-factory/src/actions/actions-graph.ts`](actions/actions-graph.ts.md)
- [`packages/agent-factory/src/actions/actions-map.ts`](actions/actions-map.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-test-kit.ts`](actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/calling-agent.ts`](actions/calling-agent.ts.md)
- [`packages/agent-factory/src/actions/scout-tool.ts`](actions/scout-tool.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](agents/explainers.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](agents/messages.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](agents/thread-agent.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](agents/thread-launch.ts.md)
- [`packages/agent-factory/src/agents/wave-flow.ts`](agents/wave-flow.ts.md)
- [`packages/agent-factory/src/answer-samples.ts`](answer-samples.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](base/base-test-kit.ts.md)
- [`packages/agent-factory/src/base/config.ts`](base/config.ts.md)
- [`packages/agent-factory/src/base/control-group.ts`](base/control-group.ts.md)
- [`packages/agent-factory/src/base/decision-ask.ts`](base/decision-ask.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/machine-sampler.ts`](base/machine-sampler.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](base/machine-usage.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](central-worktree/land.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md)
- [`packages/agent-factory/src/core.ts`](core.ts.md)
- [`packages/agent-factory/src/detail-text.ts`](detail-text.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](notify/notify.ts.md)
- [`packages/agent-factory/src/pi/defaults-command.ts`](pi/defaults-command.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](pi/task-detail-tui.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](plan/architect.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](plan/architecture-result.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](plan/brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](plan/coder-kind.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](plan/feedback.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](plan/graph.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](plan/plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan/plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](plan/plan-views.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](plan/planner.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](plan/work-graph.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](pool/agent-usage.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/core-sizes.ts`](pool/core-sizes.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](pool/launch-record.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/test-streaks.ts`](pool/test-streaks.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/insights-card.ts`](stats/insights-card.ts.md)
- [`packages/agent-factory/src/stats/insights-comparison.ts`](stats/insights-comparison.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](stats/insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](stats/insights-machine.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](stats/insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](stats/insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](stats/insights-specs.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](stats/insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights-task-times.ts`](stats/insights-task-times.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](task/coder-inbox.ts.md)
- [`packages/agent-factory/src/task/coder-messages.ts`](task/coder-messages.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](task/gates.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](task/merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](task/ops.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](task/output-limits.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](task/pipeline.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](task/reviewer.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](task/runner.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](task/tasks.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](task/thread-task.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](task/tool-outbox.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/brainstorm-settled.ts`](views/brainstorm-settled.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](views/cards.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/session-widget.ts`](views/session-widget.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](views/task-detail.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](views/view-fixtures.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](views/view-rows.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave-graph/waiting.ts`](wave-graph/waiting.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](wave/role-figures.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](wave/scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](wave/wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](wave/wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](wave/wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave/wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave/wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave/wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave/wave-views.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](wave/wave-wait.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](workspace/workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](workspace/workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskView`](#interface-TaskView) | interface | ×23 | ×67 | A task as every client sees it. `running`: a live runner holds the task. | `packages/agent-factory/src/answers.ts:257-333` |
| [`State`](#interface-State) | type | ×22 | ×46 | `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a task… | `packages/agent-factory/src/answers.ts:23` |
| [`WaveView`](#interface-WaveView) | interface | ×21 | ×64 | A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks. | `packages/agent-factory/src/answers.ts:466-521` |
| [`WaveStage`](#interface-WaveStage) | type | ×20 | ×43 |  | `packages/agent-factory/src/answers.ts:375` |
| [`AgentLaunch`](#interface-AgentLaunch) | interface | ×16 | ×28 | One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed. | `packages/agent-factory/src/answers.ts:37-43` |
| [`PlanState`](#interface-PlanState) | interface | ×16 | ×70 |  | `packages/agent-factory/src/answers.ts:538-558` |
| [`Usage`](#interface-Usage) | type | ×16 | ×52 | Tokens and cost (dollars) of model calls; `input` is uncached input tokens. | `packages/agent-factory/src/answers.ts:206` |
| [`AgentType`](#interface-AgentType) | type | ×13 | ×31 |  | `packages/agent-factory/src/answers.ts:682` |
| [`TaskRole`](#interface-TaskRole) | type | ×11 | ×19 |  | `packages/agent-factory/src/answers.ts:190` |
| [`WaveDeclaration`](#interface-WaveDeclaration) | interface | ×11 | ×26 | Line 1 of a wave's file. `base`: the commit the wave branched from; `origin`: the declaring Pi session's id. `after`:… | `packages/agent-factory/src/answers.ts:393-423` |
| [`TASK_ROLES`](#interface-TASK_ROLES) | constant | ×10 | ×15 | Which system prompt a task's agent starts with; absent: coder. | `packages/agent-factory/src/answers.ts:189` |
| [`BrainstormLook`](#interface-BrainstormLook) | type | ×9 | ×19 |  | `packages/agent-factory/src/answers.ts:616` |
| [`DecisionAsk`](#interface-DecisionAsk) | type | ×9 | ×14 | The structured fields of an ask to the supervisor. `default`: the label of the option taken when nobody answers. | `packages/agent-factory/src/answers.ts:250` |
| [`Tier`](#interface-Tier) | type | ×9 | ×28 |  | `packages/agent-factory/src/answers.ts:193` |
| [`MachineUsage`](#interface-MachineUsage) | type | ×8 | ×22 | Every figure is null when it could not be measured. | `packages/agent-factory/src/answers.ts:955-962` |
| [`StoredSettings`](#interface-StoredSettings) | type | ×8 | ×14 | Settings as stored or given: every key optional. | `packages/agent-factory/src/answers.ts:199` |
| [`AgentRow`](#interface-AgentRow) | interface | ×7 | ×32 | One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it. | `packages/agent-factory/src/answers.ts:1219-1235` |
| [`CommandFact`](#interface-CommandFact) | type | ×7 | ×18 | One measured command. | `packages/agent-factory/src/answers.ts:970-985` |
| [`Finding`](#interface-Finding) | interface | ×7 | ×18 |  | `packages/agent-factory/src/answers.ts:44-51` |
| [`PlanSpecification`](#interface-PlanSpecification) | interface | ×7 | ×11 | One brainstorm specification of the plan, as stored on its record; ids `specification-&lt;n>`. | `packages/agent-factory/src/answers.ts:590-601` |
| [`Unknown`](#interface-Unknown) | interface | ×7 | ×13 | Data a derivation could not know; `why`: one line. | `packages/agent-factory/src/answers.ts:1213-1217` |
| [`WorkspaceView`](#interface-WorkspaceView) | type | ×7 | ×25 | The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`. | `packages/agent-factory/src/answers.ts:1386-1438` |
| [`ANSWER_VERSIONS`](#interface-ANSWER_VERSIONS) | constant | ×6 | ×10 | The current version of each published answer; a break of `brainstorm.get` raises `waves.list` too, which nests it. | `packages/agent-factory/src/answers.ts:12` |
| [`AgentRun`](#interface-AgentRun) | interface | ×6 | ×19 | One agent, wherever it ran (contract `metrics`). | `packages/agent-factory/src/answers.ts:817-838` |
| [`GateData`](#interface-GateData) | type | ×6 | ×11 | A gate step of a round (`gates`), a merge (`merge_gates`) or an `after_merge` hook, as the session stores it. | `packages/agent-factory/src/answers.ts:134` |
| [`Insights`](#interface-Insights) | interface | ×6 | ×11 | The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave,… | `packages/agent-factory/src/answers.ts:1169-1211` |
| [`MODEL_ROLES`](#interface-MODEL_ROLES) | constant | ×6 | ×6 |  | `packages/agent-factory/src/answers.ts:194` |
| [`WaveDependency`](#interface-WaveDependency) | interface | ×6 | ×11 | A cross-repository dependency of a plan wave: the primary checkout of the other repository and the full sha it is… | `packages/agent-factory/src/answers.ts:386` |
| [`WaveTableRow`](#interface-WaveTableRow) | interface | ×6 | ×17 | One agent of a wave. | `packages/agent-factory/src/answers.ts:766-786` |
| [`BrainstormAnswer`](#interface-BrainstormAnswer) | type | ×5 | ×6 | The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs, its relation graph and the… | `packages/agent-factory/src/answers.ts:1259` |
| [`BrainstormRecordName`](#interface-BrainstormRecordName) | type | ×5 | ×17 |  | `packages/agent-factory/src/answers.ts:614` |
| [`FINAL_SCOUT_STATES`](#interface-FINAL_SCOUT_STATES) | constant | ×5 | ×8 |  | `packages/agent-factory/src/answers.ts:244` |
| [`NoteData`](#interface-NoteData) | interface | ×5 | ×11 | A coder's note (`factory_note`); `task`: the wave task a handover goes to. | `packages/agent-factory/src/answers.ts:179-185` |
| [`OrchestratorView`](#interface-OrchestratorView) | interface | ×5 | ×5 | A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of… | `packages/agent-factory/src/answers.ts:1240-1257` |
| [`PlanView`](#interface-PlanView) | interface | ×5 | ×18 | A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.… | `packages/agent-factory/src/answers.ts:564-571` |
| [`TIERS`](#interface-TIERS) | constant | ×5 | ×8 | The model tiers a project names, the least capable first; `roles` say which role runs on which. `cheap` is no agent's:… | `packages/agent-factory/src/answers.ts:192` |
| [`WaveReview`](#interface-WaveReview) | type | ×5 | ×8 |  | `packages/agent-factory/src/answers.ts:432-450` |
| [`WaveTable`](#interface-WaveTable) | interface | ×5 | ×9 |  | `packages/agent-factory/src/answers.ts:803-815` |
| [`BRAINSTORM_RECORDS`](#interface-BRAINSTORM_RECORDS) | constant | ×4 | ×10 |  | `packages/agent-factory/src/answers.ts:613` |
| [`GateStep`](#interface-GateStep) | interface | ×4 | ×14 |  | `packages/agent-factory/src/answers.ts:94-106` |
| [`MachineSample`](#interface-MachineSample) | type | ×4 | ×9 | The whole machine at one moment. `heavy`: the group of all measured commands; `agents`: everything else the factory… | `packages/agent-factory/src/answers.ts:987-997` |
| [`MergeData`](#interface-MergeData) | interface | ×4 | ×5 |  | `packages/agent-factory/src/answers.ts:73-81` |
| [`ReviewData`](#interface-ReviewData) | interface | ×4 | ×5 |  | `packages/agent-factory/src/answers.ts:135-147` |
| [`StateData`](#interface-StateData) | interface | ×4 | ×7 |  | `packages/agent-factory/src/answers.ts:148-152` |
| [`TaskAgents`](#interface-TaskAgents) | interface | ×4 | ×3 | A task's launches, written once by `launchTask`: they do not change between rounds. | `packages/agent-factory/src/answers.ts:83-85` |
| [`TaskTime`](#interface-TaskTime) | type | ×4 | ×11 | Where a task's time went, ms, each null when its source recorded nothing; the parts need not sum to its duration. | `packages/agent-factory/src/answers.ts:1073-1090` |
| [`Timeout`](#interface-Timeout) | type | ×4 | ×8 | A limit a step ran into: what timed out, after how long. | `packages/agent-factory/src/answers.ts:233` |
| [`UiCheck`](#interface-UiCheck) | interface | ×4 | ×9 | One check a reviewer ran (or could not run) in the task's running preview; it never rejects on its own. | `packages/agent-factory/src/answers.ts:55-63` |
| [`WaveReason`](#interface-WaveReason) | type | ×4 | ×8 |  | `packages/agent-factory/src/answers.ts:376` |
| [`WavesListAnswer`](#interface-WavesListAnswer) | type | ×4 | ×5 | The answer of `waves.list`. | `packages/agent-factory/src/answers.ts:1270` |
| [`WorkspacesListAnswer`](#interface-WorkspacesListAnswer) | type | ×4 | ×5 | The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s. | `packages/agent-factory/src/answers.ts:1440` |
| [`AgentTable`](#interface-AgentTable) | interface | ×3 | ×5 |  | `packages/agent-factory/src/answers.ts:1344-1352` |
| [`CONTEXT_PART_KINDS`](#interface-CONTEXT_PART_KINDS) | constant | ×3 | ×5 | Every kind of part in an agent's first context. | `packages/agent-factory/src/answers.ts:863` |
| [`CoderTime`](#interface-CoderTime) | interface | ×3 | ×8 | Where a coder's or documenter's time went by its session, kept with the wave because session files do not outlive it. | `packages/agent-factory/src/answers.ts:730-741` |
| [`CommandInsight`](#interface-CommandInsight) | type | ×3 | ×5 | The runs of one command on one machine in the window. A sum is over the runs whose figure is known and null when none… | `packages/agent-factory/src/answers.ts:1002-1019` |
| [`CommandUse`](#interface-CommandUse) | type | ×3 | ×3 | What a heavy command is. | `packages/agent-factory/src/answers.ts:966` |
| [`ContextPartKind`](#interface-ContextPartKind) | type | ×3 | ×9 |  | `packages/agent-factory/src/answers.ts:864` |
| [`CoreBooking`](#interface-CoreBooking) | type | ×3 | ×4 | The wait for cores before a command. | `packages/agent-factory/src/answers.ts:968` |
| [`FactoryTree`](#interface-FactoryTree) | interface | ×3 | ×3 |  | `packages/agent-factory/src/answers.ts:1336-1343` |
| [`FiveNumbers`](#interface-FiveNumbers) | type | ×3 | ×5 | Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default). | `packages/agent-factory/src/answers.ts:842` |
| [`GraphNode`](#interface-GraphNode) | type | ×3 | ×19 | `state`: a wave's stage, a task's state, an agent's status; null for a brainstorm record. `cost` (dollars, unrounded)… | `packages/agent-factory/src/answers.ts:637` |
| [`InsightTask`](#interface-InsightTask) | type | ×3 | ×6 | A task of the scope that left `pending`. `cost`: its own runs and its scouts', its reviews not counted; `rounds`: 0… | `packages/agent-factory/src/answers.ts:844` |
| [`MachineInsight`](#interface-MachineInsight) | type | ×3 | ×5 |  | `packages/agent-factory/src/answers.ts:1038-1054` |
| [`MinorFinding`](#interface-MinorFinding) | interface | ×3 | ×4 | A minor finding as stored (`TaskView.minors`, `WaveView.minors`): never starts a round, kept with its review's round. | `packages/agent-factory/src/answers.ts:65-72` |
| [`ModelRole`](#interface-ModelRole) | type | ×3 | ×6 |  | `packages/agent-factory/src/answers.ts:195` |
| [`PlanAnswer`](#interface-PlanAnswer) | type | ×3 | ×7 | The answer of `plans.get`. `standing`: where the whole plan stands over all its repositories, as its node in… | `packages/agent-factory/src/answers.ts:609` |
| [`PointsSummary`](#interface-PointsSummary) | interface | ×3 | ×5 | The counts of a merged wave's points (`points` event, `WaveFold.points`). | `packages/agent-factory/src/answers.ts:525-534` |
| [`ProviderEventKind`](#interface-ProviderEventKind) | type | ×3 | ×5 |  | `packages/agent-factory/src/answers.ts:869` |
| [`ReviewStatus`](#interface-ReviewStatus) | type | ×3 | ×4 |  | `packages/agent-factory/src/answers.ts:108` |
| [`RoundTrigger`](#interface-RoundTrigger) | type | ×3 | ×6 |  | `packages/agent-factory/src/answers.ts:686` |
| [`SessionFigures`](#interface-SessionFigures) | interface | ×3 | ×9 | What an agent's session files give, summed over its sessions. | `packages/agent-factory/src/answers.ts:695-716` |
| [`Settings`](#interface-Settings) | interface | ×3 | ×6 |  | `packages/agent-factory/src/answers.ts:25-35` |
| [`SpecificationContracts`](#interface-SpecificationContracts) | type | ×3 | ×7 |  | `packages/agent-factory/src/answers.ts:559` |
| [`Spread`](#interface-Spread) | type | ×3 | ×3 | Median and 95th percentile of the known values (linear interpolation, as `FiveNumbers`); null without one. | `packages/agent-factory/src/answers.ts:1000` |
| [`THINKING_LEVELS`](#interface-THINKING_LEVELS) | constant | ×3 | ×3 | The thinking levels of a wave's orchestrator, lowest first. | `packages/agent-factory/src/answers.ts:383` |
| [`TaskActionName`](#interface-TaskActionName) | type | ×3 | ×2 |  | `packages/agent-factory/src/answers.ts:255` |
| [`TestSelection`](#interface-TestSelection) | type | ×3 | ×5 | What a gate step said it ran: `selected` of `total` test files, or every test for `all`, the reason. | `packages/agent-factory/src/answers.ts:93` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×3 | ×4 |  | `packages/agent-factory/src/answers.ts:384` |
| [`TimelineEntry`](#interface-TimelineEntry) | type | ×3 | ×7 | One entry of `tasks.timeline`, discriminated on `kind`. | `packages/agent-factory/src/answers.ts:176` |
| [`TimelineKind`](#interface-TimelineKind) | type | ×3 | ×4 |  | `packages/agent-factory/src/answers.ts:174` |
| [`TreeRow`](#interface-TreeRow) | interface | ×3 | ×33 |  | `packages/agent-factory/src/answers.ts:1294-1327` |
| [`UsageSum`](#interface-UsageSum) | type | ×3 | ×3 | `MachineUsage` of several launches or commands: CPU fields summed over the known, peaks the highest known, each null… | `packages/agent-factory/src/answers.ts:1021` |
| [`WakeReason`](#interface-WakeReason) | type | ×3 | ×6 |  | `packages/agent-factory/src/answers.ts:231` |
| [`WaveMerge`](#interface-WaveMerge) | type | ×3 | ×4 | The commit range that reached the target: `to`, the wave's merge commit on the target, with `ref`, the ref that keeps… | `packages/agent-factory/src/answers.ts:460` |
| [`WaveOverrides`](#interface-WaveOverrides) | type | ×3 | ×4 | The settings `waves.start` got, stored with the wave. Its tasks start with `models` and `maxRounds` from them, `branch`… | `packages/agent-factory/src/answers.ts:381` |
| [`Window`](#interface-Window) | type | ×3 | ×4 | Which plans the per-task numbers span: `all` and `listed` every plan given (`listed`: a listing's window of `ms`),… | `packages/agent-factory/src/answers.ts:1355` |
| [`WorkLink`](#interface-WorkLink) | type | ×3 | ×8 | `fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its… | `packages/agent-factory/src/answers.ts:654` |
| [`WorkNode`](#interface-WorkNode) | type | ×3 | ×10 |  | `packages/agent-factory/src/answers.ts:657-677` |
| [`ArchitectView`](#interface-ArchitectView) | interface | ×2 | ×3 | The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file; `time`… | `packages/agent-factory/src/answers.ts:576-586` |
| [`CoderFigures`](#interface-CoderFigures) | interface | ×2 | ×3 |  | `packages/agent-factory/src/answers.ts:717-728` |
| [`ComparedGroup`](#interface-ComparedGroup) | type | ×2 | ×6 | The figures of the waves whose coders ran on `coderModels`; null: all waves of the side. | `packages/agent-factory/src/answers.ts:1145-1158` |
| [`ErrorLog`](#interface-ErrorLog) | type | ×2 | ×3 | Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider`… | `packages/agent-factory/src/answers.ts:933-938` |
| [`FEEDBACK_KINDS`](#interface-FEEDBACK_KINDS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/answers.ts:234` |
| [`FolderWaits`](#interface-FolderWaits) | type | ×2 | ×3 | Per role with a `slot_wait` span in scope: how long its launches waited for their folder. `peakInUse` and `cap`: the… | `packages/agent-factory/src/answers.ts:929` |
| [`GateKind`](#interface-GateKind) | type | ×2 | ×3 |  | `packages/agent-factory/src/answers.ts:867` |
| [`GraphSpan`](#interface-GraphSpan) | type | ×2 | ×3 | ISO times; `end` null while it runs or does not rest, never earlier than `start`. | `packages/agent-factory/src/answers.ts:622` |
| [`InsightOutlier`](#interface-InsightOutlier) | type | ×2 | ×4 | An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `&lt;type>:&lt;id>`… | `packages/agent-factory/src/answers.ts:846` |
| [`InsightSummary`](#interface-InsightSummary) | type | ×2 | ×2 | What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`. | `packages/agent-factory/src/answers.ts:1098-1113` |
| [`LaunchComposition`](#interface-LaunchComposition) | type | ×2 | ×2 | Launch contexts of a role: chars summed over `launches`, `share` of their sum. | `packages/agent-factory/src/answers.ts:877` |
| [`MapCoverage`](#interface-MapCoverage) | type | ×2 | ×3 | File counts of a repository's map by state. | `packages/agent-factory/src/answers.ts:871` |
| [`ModelSettings`](#interface-ModelSettings) | type | ×2 | ×8 |  | `packages/agent-factory/src/answers.ts:200` |
| [`OrchestrationOverhead`](#interface-OrchestrationOverhead) | type | ×2 | ×2 | Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to… | `packages/agent-factory/src/answers.ts:908-911` |
| [`ParallelismInsight`](#interface-ParallelismInsight) | type | ×2 | ×2 |  | `packages/agent-factory/src/answers.ts:915` |
| [`PerTask`](#interface-PerTask) | interface | ×2 | ×1 | Per done task of the window's plans, each over the same tasks: `cost` and `time` the means of the tasks' own,… | `packages/agent-factory/src/answers.ts:1360-1368` |
| [`PressurePoint`](#interface-PressurePoint) | type | ×2 | ×5 | One of at most 120 equal spans of the window; a span without a sample is left out. Shares are the span's means, 0..1. | `packages/agent-factory/src/answers.ts:1025-1037` |
| [`Promotion`](#interface-Promotion) | interface | ×2 | ×5 | A promotion of the release to its repository's master head (`release.promote`). | `packages/agent-factory/src/answers.ts:340-353` |
| [`RUNTIME_PARTS`](#interface-RUNTIME_PARTS) | constant | ×2 | ×6 | A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`. | `packages/agent-factory/src/answers.ts:887` |
| [`ReleaseStatus`](#interface-ReleaseStatus) | interface | ×2 | ×5 | `release.status`. | `packages/agent-factory/src/answers.ts:355-371` |
| [`ResolvedSettings`](#interface-ResolvedSettings) | type | ×2 | ×4 | A repository's stored settings over the factory's defaults. | `packages/agent-factory/src/answers.ts:202` |
| [`RoleContext`](#interface-RoleContext) | type | ×2 | ×4 | Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no… | `packages/agent-factory/src/answers.ts:879-884` |
| [`RoleWaiting`](#interface-RoleWaiting) | type | ×2 | ×2 | waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first. | `packages/agent-factory/src/answers.ts:923` |
| [`RoundData`](#interface-RoundData) | interface | ×2 | ×3 |  | `packages/agent-factory/src/answers.ts:129-132` |
| [`RuntimeBreakdown`](#interface-RuntimeBreakdown) | type | ×2 | ×5 |  | `packages/agent-factory/src/answers.ts:891-897` |
| [`RuntimeInsight`](#interface-RuntimeInsight) | type | ×2 | ×2 | `breakdown` null: the wave predates the run facts; `total`: the covered waves' breakdowns summed, null: none covered. | `packages/agent-factory/src/answers.ts:899-902` |
| [`SettingsSource`](#interface-SettingsSource) | type | ×2 | ×2 | Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch. | `packages/agent-factory/src/answers.ts:204` |
| [`Severity`](#interface-Severity) | type | ×2 | ×5 |  | `packages/agent-factory/src/answers.ts:24` |
| [`SlotWait`](#interface-SlotWait) | type | ×2 | ×2 | What a runner waits for: cores of the machine's budget (`core-budget.ts`) or a pi-slot. | `packages/agent-factory/src/answers.ts:246` |
| [`SpecificationOutcome`](#interface-SpecificationOutcome) | type | ×2 | ×4 | A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null… | `packages/agent-factory/src/answers.ts:941-947` |
| [`SpecificationState`](#interface-SpecificationState) | type | ×2 | ×3 | `waves`: the tags of the plan's waves that name the specification, oldest first. `cost`: the sum of their known costs… | `packages/agent-factory/src/answers.ts:605` |
| [`SubjectUsage`](#interface-SubjectUsage) | type | ×2 | ×2 | What worked for one subject: its agents' launches and its measured commands. | `packages/agent-factory/src/answers.ts:1023` |
| [`TaskRound`](#interface-TaskRound) | type | ×2 | ×5 | One round of a task; cost in dollars. Its times and cost come from `CoderTime`, null for a wave kept without it. | `packages/agent-factory/src/answers.ts:1057-1071` |
| [`ToolFailures`](#interface-ToolFailures) | type | ×2 | ×2 | Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures. | `packages/agent-factory/src/answers.ts:918` |
| [`ToolInputShare`](#interface-ToolInputShare) | type | ×2 | ×2 | Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first. | `packages/agent-factory/src/answers.ts:905` |
| [`ToolProbes`](#interface-ToolProbes) | type | ×2 | ×2 | Probes of a tool, from the tool-failure logs. | `packages/agent-factory/src/answers.ts:920` |
| [`UsageSubject`](#interface-UsageSubject) | type | ×2 | ×4 | Whom a command or agent works for; every field null when unknown. | `packages/agent-factory/src/answers.ts:964` |
| [`WAVES_LIST_FULL_PARTS`](#interface-WAVES_LIST_FULL_PARTS) | constant | ×2 | ×2 | The parts of the full answer, which a call without `parts` gets. | `packages/agent-factory/src/answers.ts:1280` |
| [`WORKSPACE_ACTIONS`](#interface-WORKSPACE_ACTIONS) | constant | ×2 | ×3 | The actions whose acceptance depends on the workspace's state. | `packages/agent-factory/src/answers.ts:1383` |
| [`WaveComparison`](#interface-WaveComparison) | type | ×2 | ×3 | The merged waves before and after a time or a release; each side holds the group of all its waves first, then one per… | `packages/agent-factory/src/answers.ts:1160-1167` |
| [`WaveFinding`](#interface-WaveFinding) | interface | ×2 | ×2 | A reported finding as a wave shows it; `task` null: not a task's. | `packages/agent-factory/src/answers.ts:236-242` |
| [`WaveGate`](#interface-WaveGate) | type | ×2 | ×4 | `flaky`: the failing test names (else the commands) of the steps that failed and then passed on their rerun; absent… | `packages/agent-factory/src/answers.ts:454` |
| [`WaveMeasures`](#interface-WaveMeasures) | type | ×2 | ×14 | What one wave took and cost, apart from its waiting for earlier waves (contract insights-comparison). | `packages/agent-factory/src/answers.ts:1115-1143` |
| [`WaveTime`](#interface-WaveTime) | type | ×2 | ×2 | Wall time in ms. Parallel tasks sum, so the parts may exceed `total` (from its first `building` to its end or now). | `packages/agent-factory/src/answers.ts:523` |
| [`WaveUpdate`](#interface-WaveUpdate) | type | ×2 | ×2 | One `update` event as `waves.get` shows it: the task's `key` (null: the wave's own) and the fields it changed. | `packages/agent-factory/src/answers.ts:462` |
| [`WavesListPartsAnswer`](#interface-WavesListPartsAnswer) | type | ×2 | ×3 | The answer of `waves.list` with `parts`: `version` and the parts named, any other absent. | `packages/agent-factory/src/answers.ts:1284` |
| [`WorkGraph`](#interface-WorkGraph) | type | ×2 | ×2 |  | `packages/agent-factory/src/answers.ts:678` |
| [`WorkspaceState`](#interface-WorkspaceState) | type | ×2 | ×5 |  | `packages/agent-factory/src/answers.ts:1381` |
| [`WorkspaceSync`](#interface-WorkspaceSync) | type | ×2 | ×4 | The answer of `workspaces.sync`; `reinstalled`: the package directories reinstalled. | `packages/agent-factory/src/answers.ts:1442` |
| [`ArchitectTurnView`](#interface-ArchitectTurnView) | type | ×1 | ×1 | `specifications`: a done turn's contracts per specification, else empty. | `packages/agent-factory/src/answers.ts:588` |
| [`BrainstormGraph`](#interface-BrainstormGraph) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:638` |
| [`BrainstormItem`](#interface-BrainstormItem) | type | ×1 | ×5 | A brainstorm record's item as memory-store stores it: its record's fields beside these. | `packages/agent-factory/src/answers.ts:14` |
| [`BrainstormLog`](#interface-BrainstormLog) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:615` |
| [`BrainstormSettledPart`](#interface-BrainstormSettledPart) | type | ×1 | ×1 | What hangs under the plans that ended: waves, tasks, agents and points with their graph nodes. | `packages/agent-factory/src/answers.ts:1261` |
| [`BrainstormSplitAnswer`](#interface-BrainstormSplitAnswer) | type | ×1 | ×1 | The answer of `brainstorm.get` with `held`: the settled part is left out of the rest and comes apart, `part` null when… | `packages/agent-factory/src/answers.ts:1263` |
| [`COMMIT_TITLE_RE`](#interface-COMMIT_TITLE_RE) | constant | ×1 | ×1 | A conventional commit subject: the form the title of a task or wave must have. | `packages/agent-factory/src/answers.ts:187` |
| [`DecisionOption`](#interface-DecisionOption) | type | ×1 | ×1 | One way to decide an ask; exactly one option of an ask is `recommended: true`. | `packages/agent-factory/src/answers.ts:248` |
| [`ExplainerState`](#interface-ExplainerState) | interface | ×1 | ×6 | What the explainer of one repository's findings does (`explainers.wake`, `explainers.cleanUp`, `explainers.get`). | `packages/agent-factory/src/answers.ts:1445-1458` |
| [`GateTime`](#interface-GateTime) | type | ×1 | ×2 | Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those… | `packages/agent-factory/src/answers.ts:890` |
| [`GraphCommit`](#interface-GraphCommit) | type | ×1 | ×1 | A merged task's commit: git's short hash and its subject line. | `packages/agent-factory/src/answers.ts:624` |
| [`GraphNodeKind`](#interface-GraphNodeKind) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:617` |
| [`GraphStatus`](#interface-GraphStatus) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:618` |
| [`InputTokens`](#interface-InputTokens) | type | ×1 | ×1 | Input tokens by kind, as reported; `uncached` is `Usage.input`. | `packages/agent-factory/src/answers.ts:691` |
| [`InsightDay`](#interface-InsightDay) | type | ×1 | ×1 | The waves begun on one UTC day (`YYYY-MM-DD`). `tasks`: merged; `sentBackShare`: of the tasks with recorded rounds,… | `packages/agent-factory/src/answers.ts:1096` |
| [`InsightFinding`](#interface-InsightFinding) | type | ×1 | ×8 | One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline;… | `packages/agent-factory/src/answers.ts:1094` |
| [`InsightLane`](#interface-InsightLane) | type | ×1 | ×1 | One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown. | `packages/agent-factory/src/answers.ts:949` |
| [`ListedTask`](#interface-ListedTask) | type | ×1 | ×1 | A row of `tasks.list`: the view without the texts and histories that grow with its rounds; `tasks.get` answers those. | `packages/agent-factory/src/answers.ts:335` |
| [`MAP_VIEW_ROLES`](#interface-MAP_VIEW_ROLES) | constant | ×1 | ×1 | `orchestrator` is the orchestrator (the architect's index also lists files), `coder` every role launched on a task's… | `packages/agent-factory/src/answers.ts:1463` |
| [`MapAgentView`](#interface-MapAgentView) | interface | ×1 | ×1 | `note` only when the map cannot be read: then `parts` is empty. | `packages/agent-factory/src/answers.ts:1470-1478` |
| [`MapPartKind`](#interface-MapPartKind) | type | ×1 | ×1 | `always`: in every launch context of the role; `on-demand`: in a launch whose goal or task names the directory. | `packages/agent-factory/src/answers.ts:1466` |
| [`MapViewPart`](#interface-MapViewPart) | type | ×1 | ×2 | One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always… | `packages/agent-factory/src/answers.ts:1468` |
| [`MapViewRole`](#interface-MapViewRole) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:1464` |
| [`OrchestratorFigures`](#interface-OrchestratorFigures) | interface | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:742-750` |
| [`OutputTokens`](#interface-OutputTokens) | type | ×1 | ×1 | Output tokens by kind. `reasoning`: as the provider reported it (`usage.reasoning`, 0 when absent); `toolArguments`:… | `packages/agent-factory/src/answers.ts:689` |
| [`PLAN_MAP_KEYS`](#interface-PLAN_MAP_KEYS) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:1291` |
| [`PlanMap`](#interface-PlanMap) | type | ×1 | ×3 | A plan's map numbers, summed over its stores' map reports. | `packages/agent-factory/src/answers.ts:1293` |
| [`PlanStageFields`](#interface-PlanStageFields) | type | ×1 | ×2 | What a plan's answers carry of its state besides the waves. | `packages/agent-factory/src/answers.ts:603` |
| [`QuestionData`](#interface-QuestionData) | interface | ×1 | ×1 | What the coder asked its partner, the wave's orchestrator or its supervisor, with `factory_message`. | `packages/agent-factory/src/answers.ts:154-161` |
| [`ReviewScope`](#interface-ReviewScope) | type | ×1 | ×1 | How much of a change a review's diff held, not what its reviewer chose to read. | `packages/agent-factory/src/answers.ts:431` |
| [`ReviewerFigures`](#interface-ReviewerFigures) | interface | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:751-760` |
| [`RoleInsight`](#interface-RoleInsight) | interface | ×1 | ×2 | One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a… | `packages/agent-factory/src/answers.ts:848-861` |
| [`RoleSum`](#interface-RoleSum) | interface | ×1 | ×1 | Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and… | `packages/agent-factory/src/answers.ts:788-793` |
| [`RuntimePart`](#interface-RuntimePart) | type | ×1 | ×10 |  | `packages/agent-factory/src/answers.ts:888` |
| [`ScoutFigures`](#interface-ScoutFigures) | interface | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:761-764` |
| [`ScoutRow`](#interface-ScoutRow) | type | ×1 | ×1 | A scout as a view row: `usage` its own calls (cost in dollars, unrounded; null: unknown), `context` the tokens its… | `packages/agent-factory/src/answers.ts:464` |
| [`ScoutState`](#interface-ScoutState) | type | ×1 | ×4 |  | `packages/agent-factory/src/answers.ts:243` |
| [`SummaryWave`](#interface-SummaryWave) | type | ×1 | ×2 | A wave a finding or the costliest list names; `figure`: its own figure in words. | `packages/agent-factory/src/answers.ts:1092` |
| [`TASK_ACTIONS`](#interface-TASK_ACTIONS) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:254` |
| [`TaskData`](#interface-TaskData) | interface | ×1 | ×2 | What the `factory-task` entry records of a task. | `packages/agent-factory/src/answers.ts:113-128` |
| [`TimeShare`](#interface-TimeShare) | type | ×1 | ×2 | ms and its share (0..1) of the whole it is part of; share null when that whole is 0. | `packages/agent-factory/src/answers.ts:874` |
| [`ToolUse`](#interface-ToolUse) | type | ×1 | ×2 | One tool's calls by one agent: `outTokens` their arguments written, `inTokens` their results read, both estimated. | `packages/agent-factory/src/answers.ts:693` |
| [`TreeHeader`](#interface-TreeHeader) | interface | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:1328-1335` |
| [`TreeMark`](#interface-TreeMark) | type | ×1 | ×8 |  | `packages/agent-factory/src/answers.ts:1288` |
| [`TrendPoint`](#interface-TrendPoint) | type | ×1 | ×1 | One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks. | `packages/agent-factory/src/answers.ts:951` |
| [`TypeTotal`](#interface-TypeTotal) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:1353` |
| [`UI_CHECK_RESULTS`](#interface-UI_CHECK_RESULTS) | constant | ×1 | ×3 |  | `packages/agent-factory/src/answers.ts:52` |
| [`UiCheckResult`](#interface-UiCheckResult) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:53` |
| [`WAKE_REASONS`](#interface-WAKE_REASONS) | constant | ×1 | ×2 | Why a wave's orchestrator was woken for one turn. | `packages/agent-factory/src/answers.ts:208-230` |
| [`WAVES_LIST_SHORT_PARTS`](#interface-WAVES_LIST_SHORT_PARTS) | constant | ×1 | ×1 | The parts a call gets only by name. | `packages/agent-factory/src/answers.ts:1282` |
| [`WaveFlow`](#interface-WaveFlow) | interface | ×1 | ×4 | How the wave's time flowed between its tasks and agents. | `packages/agent-factory/src/answers.ts:795-802` |
| [`WaveListRow`](#interface-WaveListRow) | type | ×1 | ×1 | A wave as one line of a listing: the fields of its `WaveView` that need no text of its work. `origin`: absent in the… | `packages/agent-factory/src/answers.ts:1272` |
| [`WaveParallelism`](#interface-WaveParallelism) | type | ×1 | ×1 | Sum of a wave's rows' known wallMs over its wall time; `coders*` from the table's flow. | `packages/agent-factory/src/answers.ts:914` |
| [`WaveState`](#interface-WaveState) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:607` |
| [`WaveTaskState`](#interface-WaveTaskState) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:606` |
| [`WavesListPart`](#interface-WavesListPart) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:1278` |
| [`WavesListParts`](#interface-WavesListParts) | type | ×1 | ×2 | Every part a `waves.list` call can name in `parts`: those of the full answer and three short ones. | `packages/agent-factory/src/answers.ts:1277` |
| [`WorkAction`](#interface-WorkAction) | type | ×1 | ×1 | What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no… | `packages/agent-factory/src/answers.ts:656` |
| [`WorkState`](#interface-WorkState) | type | ×1 | ×1 | draft: a plan the owner has not approved. parked: such a plan set aside by the owner. waiting: starts by itself once… | `packages/agent-factory/src/answers.ts:649` |
| [`WorkspaceActionName`](#interface-WorkspaceActionName) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:1384` |
| [`ErrorRow`](#interface-ErrorRow) | type | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:931` |
| [`GATE_KINDS`](#interface-GATE_KINDS) | constant | ×0 | ×0 | `merge_batch`: one run for several merges of the queue, recorded for the merge that ran it. | `packages/agent-factory/src/answers.ts:866` |
| [`GatePhase`](#interface-GatePhase) | type | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:107` |
| [`GraphAgent`](#interface-GraphAgent) | type | ×0 | ×0 | An agent node's launch (null while none is recorded), first-request cache share and its `contexts.get` handle. | `packages/agent-factory/src/answers.ts:626` |
| [`GraphTokens`](#interface-GraphTokens) | type | ×0 | ×0 | `input` the uncached input: the four never overlap. | `packages/agent-factory/src/answers.ts:620` |
| [`PROVIDER_EVENT_KINDS`](#interface-PROVIDER_EVENT_KINDS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:868` |
| [`REVIEW_SCOPES`](#interface-REVIEW_SCOPES) | constant | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:424-429` |
| [`ROUND_TRIGGERS`](#interface-ROUND_TRIGGERS) | constant | ×0 | ×0 | What opened a task's round. | `packages/agent-factory/src/answers.ts:685` |
| [`Roles`](#interface-Roles) | type | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:197` |
| [`TaskViewRound`](#interface-TaskViewRound) | interface | ×0 | ×0 | A round of a task and the agents it ran with (`TaskView.rounds`). | `packages/agent-factory/src/answers.ts:87-91` |
| [`TierModels`](#interface-TierModels) | type | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:196` |
| [`TimelineData`](#interface-TimelineData) | interface | ×0 | ×0 | `coder` and `user`: the text of a message; the others carry the `factory-*` entry's data unchanged. | `packages/agent-factory/src/answers.ts:163-173` |
| [`TreeCount`](#interface-TreeCount) | type | ×0 | ×0 | `&lt;done>/&lt;total> tasks` or `&lt;done>/&lt;total> specifications`. | `packages/agent-factory/src/answers.ts:1290` |
| [`TreeRowKind`](#interface-TreeRowKind) | type | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:1285` |
| [`TreeRowType`](#interface-TreeRowType) | type | ×0 | ×0 | The type column: an agent's role, or the stage of a row that is no single agent. | `packages/agent-factory/src/answers.ts:1287` |
| [`WorkKind`](#interface-WorkKind) | type | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:639` |
| [`WorkspaceConflict`](#interface-WorkspaceConflict) | interface | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:1370-1377` |

<a id="interface-TaskView"></a>

**`TaskView`** · `packages/agent-factory/src/answers.ts:257-333` · interface · ×23 files · ×67 uses

```ts
export interface TaskView
```

A task as every client sees it. `running`: a live runner holds the task.

<a id="interface-State"></a>

**`State`** · `packages/agent-factory/src/answers.ts:23` · type · ×22 files · ×46 uses

```ts
export type State
```

`waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
verdict comes as `/factory reviewed`.

<a id="interface-WaveView"></a>

**`WaveView`** · `packages/agent-factory/src/answers.ts:466-521` · interface · ×21 files · ×64 uses

```ts
export interface WaveView extends Omit<WaveDeclaration, "overrides" | "after" | "isQueued" | "base" | "contracts">
```

A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks.

<a id="interface-WaveStage"></a>

**`WaveStage`** · `packages/agent-factory/src/answers.ts:375` · type · ×20 files · ×43 uses

```ts
export type WaveStage
```

<a id="interface-AgentLaunch"></a>

**`AgentLaunch`** · `packages/agent-factory/src/answers.ts:37-43` · interface · ×16 files · ×28 uses

```ts
export interface AgentLaunch
```

One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed.

<a id="interface-PlanState"></a>

**`PlanState`** · `packages/agent-factory/src/answers.ts:538-558` · interface · ×16 files · ×70 uses

```ts
export interface PlanState
```

<a id="interface-Usage"></a>

**`Usage`** · `packages/agent-factory/src/answers.ts:206` · type · ×16 files · ×52 uses

```ts
export type Usage
```

Tokens and cost (dollars) of model calls; `input` is uncached input tokens.

<a id="interface-AgentType"></a>

**`AgentType`** · `packages/agent-factory/src/answers.ts:682` · type · ×13 files · ×31 uses

```ts
export type AgentType
```

<a id="interface-TaskRole"></a>

**`TaskRole`** · `packages/agent-factory/src/answers.ts:190` · type · ×11 files · ×19 uses

```ts
export type TaskRole
```

<a id="interface-WaveDeclaration"></a>

**`WaveDeclaration`** · `packages/agent-factory/src/answers.ts:393-423` · interface · ×11 files · ×26 uses

```ts
export interface WaveDeclaration
```

Line 1 of a wave's file. `base`: the commit the wave branched from; `origin`: the declaring Pi session's id. `after`:
the ids of the waves it waits for (absent: none); such a wave is declared `queued`, its branch cut at the target's
tip: its `start` event moves it to the target's tip, its new `base` (off the target: a stack commit of an earlier release).
A wave without `after` starts at once on `base`, even while its `proof` runs: its tasks wait for the proof to pass.

<a id="interface-TASK_ROLES"></a>

**`TASK_ROLES`** · `packages/agent-factory/src/answers.ts:189` · constant · ×10 files · ×15 uses

```ts
export const TASK_ROLES
```

Which system prompt a task's agent starts with; absent: coder.

<a id="interface-BrainstormLook"></a>

**`BrainstormLook`** · `packages/agent-factory/src/answers.ts:616` · type · ×9 files · ×19 uses

```ts
export type BrainstormLook
```

<a id="interface-DecisionAsk"></a>

**`DecisionAsk`** · `packages/agent-factory/src/answers.ts:250` · type · ×9 files · ×14 uses

```ts
export type DecisionAsk
```

The structured fields of an ask to the supervisor. `default`: the label of the option taken when nobody answers.

<a id="interface-Tier"></a>

**`Tier`** · `packages/agent-factory/src/answers.ts:193` · type · ×9 files · ×28 uses

```ts
export type Tier
```

<a id="interface-MachineUsage"></a>

**`MachineUsage`** · `packages/agent-factory/src/answers.ts:955-962` · type · ×8 files · ×22 uses

```ts
export type MachineUsage
```

Every figure is null when it could not be measured.

<a id="interface-StoredSettings"></a>

**`StoredSettings`** · `packages/agent-factory/src/answers.ts:199` · type · ×8 files · ×14 uses

```ts
export type StoredSettings
```

Settings as stored or given: every key optional.

<a id="interface-AgentRow"></a>

**`AgentRow`** · `packages/agent-factory/src/answers.ts:1219-1235` · interface · ×7 files · ×32 uses

```ts
export interface AgentRow extends AgentRun
```

One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it.

<a id="interface-CommandFact"></a>

**`CommandFact`** · `packages/agent-factory/src/answers.ts:970-985` · type · ×7 files · ×18 uses

```ts
export type CommandFact
```

One measured command.

<a id="interface-Finding"></a>

**`Finding`** · `packages/agent-factory/src/answers.ts:44-51` · interface · ×7 files · ×18 uses

```ts
export interface Finding
```

<a id="interface-PlanSpecification"></a>

**`PlanSpecification`** · `packages/agent-factory/src/answers.ts:590-601` · interface · ×7 files · ×11 uses

```ts
export interface PlanSpecification
```

One brainstorm specification of the plan, as stored on its record; ids `specification-<n>`.

<a id="interface-Unknown"></a>

**`Unknown`** · `packages/agent-factory/src/answers.ts:1213-1217` · interface · ×7 files · ×13 uses

```ts
export interface Unknown
```

Data a derivation could not know; `why`: one line.

<a id="interface-WorkspaceView"></a>

**`WorkspaceView`** · `packages/agent-factory/src/answers.ts:1386-1438` · type · ×7 files · ×25 uses

```ts
export type WorkspaceView
```

The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`.

<a id="interface-ANSWER_VERSIONS"></a>

**`ANSWER_VERSIONS`** · `packages/agent-factory/src/answers.ts:12` · constant · ×6 files · ×10 uses

```ts
export const ANSWER_VERSIONS
```

The current version of each published answer; a break of `brainstorm.get` raises `waves.list` too, which nests it.

<a id="interface-AgentRun"></a>

**`AgentRun`** · `packages/agent-factory/src/answers.ts:817-838` · interface · ×6 files · ×19 uses

```ts
export interface AgentRun
```

One agent, wherever it ran (contract `metrics`).

<a id="interface-GateData"></a>

**`GateData`** · `packages/agent-factory/src/answers.ts:134` · type · ×6 files · ×11 uses

```ts
export type GateData
```

A gate step of a round (`gates`), a merge (`merge_gates`) or an `after_merge` hook, as the session stores it.

<a id="interface-Insights"></a>

**`Insights`** · `packages/agent-factory/src/answers.ts:1169-1211` · interface · ×6 files · ×11 uses

```ts
export interface Insights
```

The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave, `trend` only for all.

<a id="interface-MODEL_ROLES"></a>

**`MODEL_ROLES`** · `packages/agent-factory/src/answers.ts:194` · constant · ×6 files · ×6 uses

```ts
export const MODEL_ROLES
```

<a id="interface-WaveDependency"></a>

**`WaveDependency`** · `packages/agent-factory/src/answers.ts:386` · interface · ×6 files · ×11 uses

```ts
export interface WaveDependency
```

A cross-repository dependency of a plan wave: the primary checkout of the other repository and the full sha it is provided at.

<a id="interface-WaveTableRow"></a>

**`WaveTableRow`** · `packages/agent-factory/src/answers.ts:766-786` · interface · ×6 files · ×17 uses

```ts
export interface WaveTableRow
```

One agent of a wave.

<a id="interface-BrainstormAnswer"></a>

**`BrainstormAnswer`** · `packages/agent-factory/src/answers.ts:1259` · type · ×5 files · ×6 uses

```ts
export type BrainstormAnswer
```

The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs, its relation graph and the work of its plans.

<a id="interface-BrainstormRecordName"></a>

**`BrainstormRecordName`** · `packages/agent-factory/src/answers.ts:614` · type · ×5 files · ×17 uses

```ts
export type BrainstormRecordName
```

<a id="interface-FINAL_SCOUT_STATES"></a>

**`FINAL_SCOUT_STATES`** · `packages/agent-factory/src/answers.ts:244` · constant · ×5 files · ×8 uses

```ts
export const FINAL_SCOUT_STATES: readonly ScoutState[]
```

<a id="interface-NoteData"></a>

**`NoteData`** · `packages/agent-factory/src/answers.ts:179-185` · interface · ×5 files · ×11 uses

```ts
export interface NoteData
```

A coder's note (`factory_note`); `task`: the wave task a handover goes to.

<a id="interface-OrchestratorView"></a>

**`OrchestratorView`** · `packages/agent-factory/src/answers.ts:1240-1257` · interface · ×5 files · ×5 uses

```ts
export interface OrchestratorView
```

A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of
writing. `context`: the tokens its session holds now.

<a id="interface-PlanView"></a>

**`PlanView`** · `packages/agent-factory/src/answers.ts:564-571` · interface · ×5 files · ×18 uses

```ts
export interface PlanView
```

A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.
`usage`: `runsUsage` of its agents, cost in dollars; null: none known.

<a id="interface-TIERS"></a>

**`TIERS`** · `packages/agent-factory/src/answers.ts:192` · constant · ×5 files · ×8 uses

```ts
export const TIERS
```

The model tiers a project names, the least capable first; `roles` say which role runs on which. `cheap` is no agent's: gigachad runs small one-shot chores on it.

<a id="interface-WaveReview"></a>

**`WaveReview`** · `packages/agent-factory/src/answers.ts:432-450` · type · ×5 files · ×8 uses

```ts
export type WaveReview
```

<a id="interface-WaveTable"></a>

**`WaveTable`** · `packages/agent-factory/src/answers.ts:803-815` · interface · ×5 files · ×9 uses

```ts
export interface WaveTable
```

<a id="interface-BRAINSTORM_RECORDS"></a>

**`BRAINSTORM_RECORDS`** · `packages/agent-factory/src/answers.ts:613` · constant · ×4 files · ×10 uses

```ts
export const BRAINSTORM_RECORDS
```

<a id="interface-GateStep"></a>

**`GateStep`** · `packages/agent-factory/src/answers.ts:94-106` · interface · ×4 files · ×14 uses

```ts
export interface GateStep
```

<a id="interface-MachineSample"></a>

**`MachineSample`** · `packages/agent-factory/src/answers.ts:987-997` · type · ×4 files · ×9 uses

```ts
export type MachineSample
```

The whole machine at one moment. `heavy`: the group of all measured commands; `agents`: everything else the factory runs.

<a id="interface-MergeData"></a>

**`MergeData`** · `packages/agent-factory/src/answers.ts:73-81` · interface · ×4 files · ×5 uses

```ts
export interface MergeData
```

<a id="interface-ReviewData"></a>

**`ReviewData`** · `packages/agent-factory/src/answers.ts:135-147` · interface · ×4 files · ×5 uses

```ts
export interface ReviewData
```

<a id="interface-StateData"></a>

**`StateData`** · `packages/agent-factory/src/answers.ts:148-152` · interface · ×4 files · ×7 uses

```ts
export interface StateData
```

<a id="interface-TaskAgents"></a>

**`TaskAgents`** · `packages/agent-factory/src/answers.ts:83-85` · interface · ×4 files · ×3 uses

```ts
export interface TaskAgents
```

A task's launches, written once by `launchTask`: they do not change between rounds.

<a id="interface-TaskTime"></a>

**`TaskTime`** · `packages/agent-factory/src/answers.ts:1073-1090` · type · ×4 files · ×11 uses

```ts
export type TaskTime
```

Where a task's time went, ms, each null when its source recorded nothing; the parts need not sum to its duration.

<a id="interface-Timeout"></a>

**`Timeout`** · `packages/agent-factory/src/answers.ts:233` · type · ×4 files · ×8 uses

```ts
export type Timeout
```

A limit a step ran into: what timed out, after how long.

<a id="interface-UiCheck"></a>

**`UiCheck`** · `packages/agent-factory/src/answers.ts:55-63` · interface · ×4 files · ×9 uses

```ts
export interface UiCheck
```

One check a reviewer ran (or could not run) in the task's running preview; it never rejects on its own.

<a id="interface-WaveReason"></a>

**`WaveReason`** · `packages/agent-factory/src/answers.ts:376` · type · ×4 files · ×8 uses

```ts
export type WaveReason
```

<a id="interface-WavesListAnswer"></a>

**`WavesListAnswer`** · `packages/agent-factory/src/answers.ts:1270` · type · ×4 files · ×5 uses

```ts
export type WavesListAnswer
```

The answer of `waves.list`.
- `brainstormRef`: the brainstorm of the session `origin`; null without a brainstorm session's `origin`
- `brainstorm`: what `brainstormRef` names, in full; null with it, and in a `brief` answer
- `workspaces`: the open workspaces of the listing's repository, every open one without a repository

<a id="interface-WorkspacesListAnswer"></a>

**`WorkspacesListAnswer`** · `packages/agent-factory/src/answers.ts:1440` · type · ×4 files · ×5 uses

```ts
export type WorkspacesListAnswer
```

The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s.

<a id="interface-AgentTable"></a>

**`AgentTable`** · `packages/agent-factory/src/answers.ts:1344-1352` · interface · ×3 files · ×5 uses

```ts
export interface AgentTable
```

<a id="interface-CONTEXT_PART_KINDS"></a>

**`CONTEXT_PART_KINDS`** · `packages/agent-factory/src/answers.ts:863` · constant · ×3 files · ×5 uses

```ts
export const CONTEXT_PART_KINDS
```

Every kind of part in an agent's first context.

<a id="interface-CoderTime"></a>

**`CoderTime`** · `packages/agent-factory/src/answers.ts:730-741` · interface · ×3 files · ×8 uses

```ts
export interface CoderTime
```

Where a coder's or documenter's time went by its session, kept with the wave because session files do not outlive it.

<a id="interface-CommandInsight"></a>

**`CommandInsight`** · `packages/agent-factory/src/answers.ts:1002-1019` · type · ×3 files · ×5 uses

```ts
export type CommandInsight
```

The runs of one command on one machine in the window. A sum is over the runs whose figure is known and null when none is; a peak is the highest known.

<a id="interface-CommandUse"></a>

**`CommandUse`** · `packages/agent-factory/src/answers.ts:966` · type · ×3 files · ×3 uses

```ts
export type CommandUse
```

What a heavy command is.

<a id="interface-ContextPartKind"></a>

**`ContextPartKind`** · `packages/agent-factory/src/answers.ts:864` · type · ×3 files · ×9 uses

```ts
export type ContextPartKind
```

<a id="interface-CoreBooking"></a>

**`CoreBooking`** · `packages/agent-factory/src/answers.ts:968` · type · ×3 files · ×4 uses

```ts
export type CoreBooking
```

The wait for cores before a command.

<a id="interface-FactoryTree"></a>

**`FactoryTree`** · `packages/agent-factory/src/answers.ts:1336-1343` · interface · ×3 files · ×3 uses

```ts
export interface FactoryTree
```

<a id="interface-FiveNumbers"></a>

**`FiveNumbers`** · `packages/agent-factory/src/answers.ts:842` · type · ×3 files · ×5 uses

```ts
export type FiveNumbers
```

Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default).

<a id="interface-GraphNode"></a>

**`GraphNode`** · `packages/agent-factory/src/answers.ts:637` · type · ×3 files · ×19 uses

```ts
export type GraphNode
```

`state`: a wave's stage, a task's state, an agent's status; null for a brainstorm record.
`cost` (dollars, unrounded) and `tokens`: an agent's own; a plan's, wave's and task's those of the agents below it; null: unknown.
`needsOwnerCount` (roots only): nodes needing the owner in the root's subtree, the root included.
`span` (wave, task and agent nodes only): null while the wave or task has not started; an agent's is never null.
`commit` (task nodes only): present once the task's change merged.
`from` of an agent: the node it worked for; a plan's own agents list every wave of the plan's specifications (its
plan record while there is none). Agents of one first `from` are listed by `span.start`. An orchestrator's and a
reviewer's `title` is "".

<a id="interface-InsightTask"></a>

**`InsightTask`** · `packages/agent-factory/src/answers.ts:844` · type · ×3 files · ×6 uses

```ts
export type InsightTask
```

A task of the scope that left `pending`. `cost`: its own runs and its scouts', its reviews not counted; `rounds`: 0 without a coder or documenter row.

<a id="interface-MachineInsight"></a>

**`MachineInsight`** · `packages/agent-factory/src/answers.ts:1038-1054` · type · ×3 files · ×5 uses

```ts
export type MachineInsight
```

<a id="interface-MinorFinding"></a>

**`MinorFinding`** · `packages/agent-factory/src/answers.ts:65-72` · interface · ×3 files · ×4 uses

```ts
export interface MinorFinding
```

A minor finding as stored (`TaskView.minors`, `WaveView.minors`): never starts a round, kept with its review's round.

<a id="interface-ModelRole"></a>

**`ModelRole`** · `packages/agent-factory/src/answers.ts:195` · type · ×3 files · ×6 uses

```ts
export type ModelRole
```

<a id="interface-PlanAnswer"></a>

**`PlanAnswer`** · `packages/agent-factory/src/answers.ts:609` · type · ×3 files · ×7 uses

```ts
export type PlanAnswer
```

The answer of `plans.get`. `standing`: where the whole plan stands over all its repositories, as its node in `BrainstormAnswer.work` says; `stage` is this store's alone.

<a id="interface-PointsSummary"></a>

**`PointsSummary`** · `packages/agent-factory/src/answers.ts:525-534` · interface · ×3 files · ×5 uses

```ts
export interface PointsSummary
```

The counts of a merged wave's points (`points` event, `WaveFold.points`).

<a id="interface-ProviderEventKind"></a>

**`ProviderEventKind`** · `packages/agent-factory/src/answers.ts:869` · type · ×3 files · ×5 uses

```ts
export type ProviderEventKind
```

<a id="interface-ReviewStatus"></a>

**`ReviewStatus`** · `packages/agent-factory/src/answers.ts:108` · type · ×3 files · ×4 uses

```ts
export type ReviewStatus
```

<a id="interface-RoundTrigger"></a>

**`RoundTrigger`** · `packages/agent-factory/src/answers.ts:686` · type · ×3 files · ×6 uses

```ts
export type RoundTrigger
```

<a id="interface-SessionFigures"></a>

**`SessionFigures`** · `packages/agent-factory/src/answers.ts:695-716` · interface · ×3 files · ×9 uses

```ts
export interface SessionFigures
```

What an agent's session files give, summed over its sessions.

<a id="interface-Settings"></a>

**`Settings`** · `packages/agent-factory/src/answers.ts:25-35` · interface · ×3 files · ×6 uses

```ts
export interface Settings
```

<a id="interface-SpecificationContracts"></a>

**`SpecificationContracts`** · `packages/agent-factory/src/answers.ts:559` · type · ×3 files · ×7 uses

```ts
export type SpecificationContracts
```

<a id="interface-Spread"></a>

**`Spread`** · `packages/agent-factory/src/answers.ts:1000` · type · ×3 files · ×3 uses

```ts
export type Spread
```

Median and 95th percentile of the known values (linear interpolation, as `FiveNumbers`); null without one.

<a id="interface-THINKING_LEVELS"></a>

**`THINKING_LEVELS`** · `packages/agent-factory/src/answers.ts:383` · constant · ×3 files · ×3 uses

```ts
export const THINKING_LEVELS
```

The thinking levels of a wave's orchestrator, lowest first.

<a id="interface-TaskActionName"></a>

**`TaskActionName`** · `packages/agent-factory/src/answers.ts:255` · type · ×3 files · ×2 uses

```ts
export type TaskActionName
```

<a id="interface-TestSelection"></a>

**`TestSelection`** · `packages/agent-factory/src/answers.ts:93` · type · ×3 files · ×5 uses

```ts
export type TestSelection
```

What a gate step said it ran: `selected` of `total` test files, or every test for `all`, the reason.

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `packages/agent-factory/src/answers.ts:384` · type · ×3 files · ×4 uses

```ts
export type ThinkingLevel
```

<a id="interface-TimelineEntry"></a>

**`TimelineEntry`** · `packages/agent-factory/src/answers.ts:176` · type · ×3 files · ×7 uses

```ts
export type TimelineEntry
```

One entry of `tasks.timeline`, discriminated on `kind`.

<a id="interface-TimelineKind"></a>

**`TimelineKind`** · `packages/agent-factory/src/answers.ts:174` · type · ×3 files · ×4 uses

```ts
export type TimelineKind
```

<a id="interface-TreeRow"></a>

**`TreeRow`** · `packages/agent-factory/src/answers.ts:1294-1327` · interface · ×3 files · ×33 uses

```ts
export interface TreeRow
```

<a id="interface-UsageSum"></a>

**`UsageSum`** · `packages/agent-factory/src/answers.ts:1021` · type · ×3 files · ×3 uses

```ts
export type UsageSum
```

`MachineUsage` of several launches or commands: CPU fields summed over the known, peaks the highest known, each null when none is known.

<a id="interface-WakeReason"></a>

**`WakeReason`** · `packages/agent-factory/src/answers.ts:231` · type · ×3 files · ×6 uses

```ts
export type WakeReason
```

<a id="interface-WaveMerge"></a>

**`WaveMerge`** · `packages/agent-factory/src/answers.ts:460` · type · ×3 files · ×4 uses

```ts
export type WaveMerge
```

The commit range that reached the target: `to`, the wave's merge commit on the target, with `ref`, the ref that
keeps the wave's last commit, and `commits`, how many. A wave of an earlier release landed squashed (`to` is that one
commit) or, before that, without `ref` and `commits`.

<a id="interface-WaveOverrides"></a>

**`WaveOverrides`** · `packages/agent-factory/src/answers.ts:381` · type · ×3 files · ×4 uses

```ts
export type WaveOverrides
```

The settings `waves.start` got, stored with the wave. Its tasks start with `models` and `maxRounds` from them,
`branch` = the wave's central branch. A declaration recorded with `squash` keeps the key; nothing reads it.

<a id="interface-Window"></a>

**`Window`** · `packages/agent-factory/src/answers.ts:1355` · type · ×3 files · ×4 uses

```ts
export type Window
```

Which plans the per-task numbers span: `all` and `listed` every plan given (`listed`: a listing's window of `ms`), `plans` the newest `n`.

<a id="interface-WorkLink"></a>

**`WorkLink`** · `packages/agent-factory/src/answers.ts:654` · type · ×3 files · ×8 uses

```ts
export type WorkLink
```

`fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its merge).
`reason`: the text stored with the link between the goals; null without one and for tasks.

<a id="interface-WorkNode"></a>

**`WorkNode`** · `packages/agent-factory/src/answers.ts:657-677` · type · ×3 files · ×10 uses

```ts
export type WorkNode
```

<a id="interface-ArchitectView"></a>

**`ArchitectView`** · `packages/agent-factory/src/answers.ts:576-586` · interface · ×2 files · ×3 uses

```ts
export interface ArchitectView
```

The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file;
`time` (ms) null: an interrupted turn has none to end at.

<a id="interface-CoderFigures"></a>

**`CoderFigures`** · `packages/agent-factory/src/answers.ts:717-728` · interface · ×2 files · ×3 uses

```ts
export interface CoderFigures
```

<a id="interface-ComparedGroup"></a>

**`ComparedGroup`** · `packages/agent-factory/src/answers.ts:1145-1158` · type · ×2 files · ×6 uses

```ts
export type ComparedGroup
```

The figures of the waves whose coders ran on `coderModels`; null: all waves of the side.

<a id="interface-ErrorLog"></a>

**`ErrorLog`** · `packages/agent-factory/src/answers.ts:933-938` · type · ×2 files · ×3 uses

```ts
export type ErrorLog
```

Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider` them per provider ("unknown" for null).

<a id="interface-FEEDBACK_KINDS"></a>

**`FEEDBACK_KINDS`** · `packages/agent-factory/src/answers.ts:234` · constant · ×2 files · ×2 uses

```ts
export const FEEDBACK_KINDS
```

<a id="interface-FolderWaits"></a>

**`FolderWaits`** · `packages/agent-factory/src/answers.ts:929` · type · ×2 files · ×3 uses

```ts
export type FolderWaits
```

Per role with a `slot_wait` span in scope: how long its launches waited for their folder. `peakInUse` and `cap`: the
most reading folders in use when one of them got its folder, and the latest cap; null for a role that waits for a
pi-slot (coders).

<a id="interface-GateKind"></a>

**`GateKind`** · `packages/agent-factory/src/answers.ts:867` · type · ×2 files · ×3 uses

```ts
export type GateKind
```

<a id="interface-GraphSpan"></a>

**`GraphSpan`** · `packages/agent-factory/src/answers.ts:622` · type · ×2 files · ×3 uses

```ts
export type GraphSpan
```

ISO times; `end` null while it runs or does not rest, never earlier than `start`.

<a id="interface-InsightOutlier"></a>

**`InsightOutlier`** · `packages/agent-factory/src/answers.ts:846` · type · ×2 files · ×4 uses

```ts
export type InsightOutlier
```

An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `<type>:<id>` handle. Never on cost.

<a id="interface-InsightSummary"></a>

**`InsightSummary`** · `packages/agent-factory/src/answers.ts:1098-1113` · type · ×2 files · ×2 uses

```ts
export type InsightSummary
```

What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`.

<a id="interface-LaunchComposition"></a>

**`LaunchComposition`** · `packages/agent-factory/src/answers.ts:877` · type · ×2 files · ×2 uses

```ts
export type LaunchComposition
```

Launch contexts of a role: chars summed over `launches`, `share` of their sum.

<a id="interface-MapCoverage"></a>

**`MapCoverage`** · `packages/agent-factory/src/answers.ts:871` · type · ×2 files · ×3 uses

```ts
export type MapCoverage
```

File counts of a repository's map by state.

<a id="interface-ModelSettings"></a>

**`ModelSettings`** · `packages/agent-factory/src/answers.ts:200` · type · ×2 files · ×8 uses

```ts
export type ModelSettings
```

<a id="interface-OrchestrationOverhead"></a>

**`OrchestrationOverhead`** · `packages/agent-factory/src/answers.ts:908-911` · type · ×2 files · ×2 uses

```ts
export type OrchestrationOverhead
```

Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to its first task's start.

<a id="interface-ParallelismInsight"></a>

**`ParallelismInsight`** · `packages/agent-factory/src/answers.ts:915` · type · ×2 files · ×2 uses

```ts
export type ParallelismInsight
```

<a id="interface-PerTask"></a>

**`PerTask`** · `packages/agent-factory/src/answers.ts:1360-1368` · interface · ×2 files · ×1 uses

```ts
export interface PerTask
```

Per done task of the window's plans, each over the same tasks: `cost` and `time` the means of the tasks' own,
`allInCost` the plans' whole cost, `throughput` the plans' durations; null without a done task or with an unknown member.

<a id="interface-PressurePoint"></a>

**`PressurePoint`** · `packages/agent-factory/src/answers.ts:1025-1037` · type · ×2 files · ×5 uses

```ts
export type PressurePoint
```

One of at most 120 equal spans of the window; a span without a sample is left out. Shares are the span's means, 0..1.

<a id="interface-Promotion"></a>

**`Promotion`** · `packages/agent-factory/src/answers.ts:340-353` · interface · ×2 files · ×5 uses

```ts
export interface Promotion
```

A promotion of the release to its repository's master head (`release.promote`).

<a id="interface-RUNTIME_PARTS"></a>

**`RUNTIME_PARTS`** · `packages/agent-factory/src/answers.ts:887` · constant · ×2 files · ×6 uses

```ts
export const RUNTIME_PARTS
```

A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`.

<a id="interface-ReleaseStatus"></a>

**`ReleaseStatus`** · `packages/agent-factory/src/answers.ts:355-371` · interface · ×2 files · ×5 uses

```ts
export interface ReleaseStatus
```

`release.status`.

<a id="interface-ResolvedSettings"></a>

**`ResolvedSettings`** · `packages/agent-factory/src/answers.ts:202` · type · ×2 files · ×4 uses

```ts
export type ResolvedSettings
```

A repository's stored settings over the factory's defaults.

<a id="interface-RoleContext"></a>

**`RoleContext`** · `packages/agent-factory/src/answers.ts:879-884` · type · ×2 files · ×4 uses

```ts
export type RoleContext
```

Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no launch recorded in scope.

<a id="interface-RoleWaiting"></a>

**`RoleWaiting`** · `packages/agent-factory/src/answers.ts:923` · type · ×2 files · ×2 uses

```ts
export type RoleWaiting
```

waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first.

<a id="interface-RoundData"></a>

**`RoundData`** · `packages/agent-factory/src/answers.ts:129-132` · interface · ×2 files · ×3 uses

```ts
export interface RoundData
```

<a id="interface-RuntimeBreakdown"></a>

**`RuntimeBreakdown`** · `packages/agent-factory/src/answers.ts:891-897` · type · ×2 files · ×5 uses

```ts
export type RuntimeBreakdown
```

<a id="interface-RuntimeInsight"></a>

**`RuntimeInsight`** · `packages/agent-factory/src/answers.ts:899-902` · type · ×2 files · ×2 uses

```ts
export type RuntimeInsight
```

`breakdown` null: the wave predates the run facts; `total`: the covered waves' breakdowns summed, null: none covered.

<a id="interface-SettingsSource"></a>

**`SettingsSource`** · `packages/agent-factory/src/answers.ts:204` · type · ×2 files · ×2 uses

```ts
export type SettingsSource
```

Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch.

<a id="interface-Severity"></a>

**`Severity`** · `packages/agent-factory/src/answers.ts:24` · type · ×2 files · ×5 uses

```ts
export type Severity
```

<a id="interface-SlotWait"></a>

**`SlotWait`** · `packages/agent-factory/src/answers.ts:246` · type · ×2 files · ×2 uses

```ts
export type SlotWait
```

What a runner waits for: cores of the machine's budget (`core-budget.ts`) or a pi-slot.

<a id="interface-SpecificationOutcome"></a>

**`SpecificationOutcome`** · `packages/agent-factory/src/answers.ts:941-947` · type · ×2 files · ×4 uses

```ts
export type SpecificationOutcome
```

A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null while a wave runs.

<a id="interface-SpecificationState"></a>

**`SpecificationState`** · `packages/agent-factory/src/answers.ts:605` · type · ×2 files · ×3 uses

```ts
export type SpecificationState
```

`waves`: the tags of the plan's waves that name the specification, oldest first. `cost`: the sum of their known costs (dollars), null when none is known.

<a id="interface-SubjectUsage"></a>

**`SubjectUsage`** · `packages/agent-factory/src/answers.ts:1023` · type · ×2 files · ×2 uses

```ts
export type SubjectUsage
```

What worked for one subject: its agents' launches and its measured commands.

<a id="interface-TaskRound"></a>

**`TaskRound`** · `packages/agent-factory/src/answers.ts:1057-1071` · type · ×2 files · ×5 uses

```ts
export type TaskRound
```

One round of a task; cost in dollars. Its times and cost come from `CoderTime`, null for a wave kept without it.

<a id="interface-ToolFailures"></a>

**`ToolFailures`** · `packages/agent-factory/src/answers.ts:918` · type · ×2 files · ×2 uses

```ts
export type ToolFailures
```

Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures.

<a id="interface-ToolInputShare"></a>

**`ToolInputShare`** · `packages/agent-factory/src/answers.ts:905` · type · ×2 files · ×2 uses

```ts
export type ToolInputShare
```

Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first.

<a id="interface-ToolProbes"></a>

**`ToolProbes`** · `packages/agent-factory/src/answers.ts:920` · type · ×2 files · ×2 uses

```ts
export type ToolProbes
```

Probes of a tool, from the tool-failure logs.

<a id="interface-UsageSubject"></a>

**`UsageSubject`** · `packages/agent-factory/src/answers.ts:964` · type · ×2 files · ×4 uses

```ts
export type UsageSubject
```

Whom a command or agent works for; every field null when unknown.

<a id="interface-WAVES_LIST_FULL_PARTS"></a>

**`WAVES_LIST_FULL_PARTS`** · `packages/agent-factory/src/answers.ts:1280` · constant · ×2 files · ×2 uses

```ts
export const WAVES_LIST_FULL_PARTS
```

The parts of the full answer, which a call without `parts` gets.

<a id="interface-WORKSPACE_ACTIONS"></a>

**`WORKSPACE_ACTIONS`** · `packages/agent-factory/src/answers.ts:1383` · constant · ×2 files · ×3 uses

```ts
export const WORKSPACE_ACTIONS
```

The actions whose acceptance depends on the workspace's state.

<a id="interface-WaveComparison"></a>

**`WaveComparison`** · `packages/agent-factory/src/answers.ts:1160-1167` · type · ×2 files · ×3 uses

```ts
export type WaveComparison
```

The merged waves before and after a time or a release; each side holds the group of all its waves first, then one per set of coder models.

<a id="interface-WaveFinding"></a>

**`WaveFinding`** · `packages/agent-factory/src/answers.ts:236-242` · interface · ×2 files · ×2 uses

```ts
export interface WaveFinding
```

A reported finding as a wave shows it; `task` null: not a task's.

<a id="interface-WaveGate"></a>

**`WaveGate`** · `packages/agent-factory/src/answers.ts:454` · type · ×2 files · ×4 uses

```ts
export type WaveGate
```

`flaky`: the failing test names (else the commands) of the steps that failed and then passed on their rerun; absent when none.

<a id="interface-WaveMeasures"></a>

**`WaveMeasures`** · `packages/agent-factory/src/answers.ts:1115-1143` · type · ×2 files · ×14 uses

```ts
export type WaveMeasures
```

What one wave took and cost, apart from its waiting for earlier waves (contract insights-comparison).

<a id="interface-WaveTime"></a>

**`WaveTime`** · `packages/agent-factory/src/answers.ts:523` · type · ×2 files · ×2 uses

```ts
export type WaveTime
```

Wall time in ms. Parallel tasks sum, so the parts may exceed `total` (from its first `building` to its end or now).

<a id="interface-WaveUpdate"></a>

**`WaveUpdate`** · `packages/agent-factory/src/answers.ts:462` · type · ×2 files · ×2 uses

```ts
export type WaveUpdate
```

One `update` event as `waves.get` shows it: the task's `key` (null: the wave's own) and the fields it changed.

<a id="interface-WavesListPartsAnswer"></a>

**`WavesListPartsAnswer`** · `packages/agent-factory/src/answers.ts:1284` · type · ×2 files · ×3 uses

```ts
export type WavesListPartsAnswer
```

The answer of `waves.list` with `parts`: `version` and the parts named, any other absent.

<a id="interface-WorkGraph"></a>

**`WorkGraph`** · `packages/agent-factory/src/answers.ts:678` · type · ×2 files · ×2 uses

```ts
export type WorkGraph
```

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `packages/agent-factory/src/answers.ts:1381` · type · ×2 files · ×5 uses

```ts
export type WorkspaceState
```

<a id="interface-WorkspaceSync"></a>

**`WorkspaceSync`** · `packages/agent-factory/src/answers.ts:1442` · type · ×2 files · ×4 uses

```ts
export type WorkspaceSync
```

The answer of `workspaces.sync`; `reinstalled`: the package directories reinstalled.

<a id="interface-ArchitectTurnView"></a>

**`ArchitectTurnView`** · `packages/agent-factory/src/answers.ts:588` · type · ×1 files · ×1 uses

```ts
export type ArchitectTurnView
```

`specifications`: a done turn's contracts per specification, else empty.

<a id="interface-BrainstormGraph"></a>

**`BrainstormGraph`** · `packages/agent-factory/src/answers.ts:638` · type · ×1 files · ×2 uses

```ts
export type BrainstormGraph
```

<a id="interface-BrainstormItem"></a>

**`BrainstormItem`** · `packages/agent-factory/src/answers.ts:14` · type · ×1 files · ×5 uses

```ts
export type BrainstormItem
```

A brainstorm record's item as memory-store stores it: its record's fields beside these.

<a id="interface-BrainstormLog"></a>

**`BrainstormLog`** · `packages/agent-factory/src/answers.ts:615` · type · ×1 files · ×2 uses

```ts
export type BrainstormLog
```

<a id="interface-BrainstormSettledPart"></a>

**`BrainstormSettledPart`** · `packages/agent-factory/src/answers.ts:1261` · type · ×1 files · ×1 uses

```ts
export type BrainstormSettledPart
```

What hangs under the plans that ended: waves, tasks, agents and points with their graph nodes.

<a id="interface-BrainstormSplitAnswer"></a>

**`BrainstormSplitAnswer`** · `packages/agent-factory/src/answers.ts:1263` · type · ×1 files · ×1 uses

```ts
export type BrainstormSplitAnswer
```

The answer of `brainstorm.get` with `held`: the settled part is left out of the rest and comes apart, `part` null when `held` is its `key`.

<a id="interface-COMMIT_TITLE_RE"></a>

**`COMMIT_TITLE_RE`** · `packages/agent-factory/src/answers.ts:187` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_TITLE_RE
```

A conventional commit subject: the form the title of a task or wave must have.

<a id="interface-DecisionOption"></a>

**`DecisionOption`** · `packages/agent-factory/src/answers.ts:248` · type · ×1 files · ×1 uses

```ts
export type DecisionOption
```

One way to decide an ask; exactly one option of an ask is `recommended: true`.

<a id="interface-ExplainerState"></a>

**`ExplainerState`** · `packages/agent-factory/src/answers.ts:1445-1458` · interface · ×1 files · ×6 uses

```ts
export interface ExplainerState
```

What the explainer of one repository's findings does (`explainers.wake`, `explainers.cleanUp`, `explainers.get`).

<a id="interface-GateTime"></a>

**`GateTime`** · `packages/agent-factory/src/answers.ts:890` · type · ×1 files · ×2 uses

```ts
export type GateTime
```

Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those killed or on a broken environment.

<a id="interface-GraphCommit"></a>

**`GraphCommit`** · `packages/agent-factory/src/answers.ts:624` · type · ×1 files · ×1 uses

```ts
export type GraphCommit
```

A merged task's commit: git's short hash and its subject line.

<a id="interface-GraphNodeKind"></a>

**`GraphNodeKind`** · `packages/agent-factory/src/answers.ts:617` · type · ×1 files · ×1 uses

```ts
export type GraphNodeKind
```

<a id="interface-GraphStatus"></a>

**`GraphStatus`** · `packages/agent-factory/src/answers.ts:618` · type · ×1 files · ×2 uses

```ts
export type GraphStatus
```

<a id="interface-InputTokens"></a>

**`InputTokens`** · `packages/agent-factory/src/answers.ts:691` · type · ×1 files · ×1 uses

```ts
export type InputTokens
```

Input tokens by kind, as reported; `uncached` is `Usage.input`.

<a id="interface-InsightDay"></a>

**`InsightDay`** · `packages/agent-factory/src/answers.ts:1096` · type · ×1 files · ×1 uses

```ts
export type InsightDay
```

The waves begun on one UTC day (`YYYY-MM-DD`). `tasks`: merged; `sentBackShare`: of the tasks with recorded rounds, those a check, a review, a conflict, a retry or the like sent back; a round a message opened does not count.

<a id="interface-InsightFinding"></a>

**`InsightFinding`** · `packages/agent-factory/src/answers.ts:1094` · type · ×1 files · ×8 uses

```ts
export type InsightFinding
```

One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline; `note`: within the recent waves.

<a id="interface-InsightLane"></a>

**`InsightLane`** · `packages/agent-factory/src/answers.ts:949` · type · ×1 files · ×1 uses

```ts
export type InsightLane
```

One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown.

<a id="interface-ListedTask"></a>

**`ListedTask`** · `packages/agent-factory/src/answers.ts:335` · type · ×1 files · ×1 uses

```ts
export type ListedTask
```

A row of `tasks.list`: the view without the texts and histories that grow with its rounds; `tasks.get` answers those.

<a id="interface-MAP_VIEW_ROLES"></a>

**`MAP_VIEW_ROLES`** · `packages/agent-factory/src/answers.ts:1463` · constant · ×1 files · ×1 uses

```ts
export const MAP_VIEW_ROLES
```

`orchestrator` is the orchestrator (the architect's index also lists files), `coder` every role launched on a task's paths.

<a id="interface-MapAgentView"></a>

**`MapAgentView`** · `packages/agent-factory/src/answers.ts:1470-1478` · interface · ×1 files · ×1 uses

```ts
export interface MapAgentView
```

`note` only when the map cannot be read: then `parts` is empty.

<a id="interface-MapPartKind"></a>

**`MapPartKind`** · `packages/agent-factory/src/answers.ts:1466` · type · ×1 files · ×1 uses

```ts
export type MapPartKind
```

`always`: in every launch context of the role; `on-demand`: in a launch whose goal or task names the directory.

<a id="interface-MapViewPart"></a>

**`MapViewPart`** · `packages/agent-factory/src/answers.ts:1468` · type · ×1 files · ×2 uses

```ts
export type MapViewPart
```

One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always part.

<a id="interface-MapViewRole"></a>

**`MapViewRole`** · `packages/agent-factory/src/answers.ts:1464` · type · ×1 files · ×1 uses

```ts
export type MapViewRole
```

<a id="interface-OrchestratorFigures"></a>

**`OrchestratorFigures`** · `packages/agent-factory/src/answers.ts:742-750` · interface · ×1 files · ×1 uses

```ts
export interface OrchestratorFigures
```

<a id="interface-OutputTokens"></a>

**`OutputTokens`** · `packages/agent-factory/src/answers.ts:689` · type · ×1 files · ×1 uses

```ts
export type OutputTokens
```

Output tokens by kind. `reasoning`: as the provider reported it (`usage.reasoning`, 0 when absent); `toolArguments`: estimated; `text`: the rest of `total`, never below 0.

<a id="interface-PLAN_MAP_KEYS"></a>

**`PLAN_MAP_KEYS`** · `packages/agent-factory/src/answers.ts:1291` · constant · ×1 files · ×1 uses

```ts
export const PLAN_MAP_KEYS
```

<a id="interface-PlanMap"></a>

**`PlanMap`** · `packages/agent-factory/src/answers.ts:1293` · type · ×1 files · ×3 uses

```ts
export type PlanMap
```

A plan's map numbers, summed over its stores' map reports.

<a id="interface-PlanStageFields"></a>

**`PlanStageFields`** · `packages/agent-factory/src/answers.ts:603` · type · ×1 files · ×2 uses

```ts
export type PlanStageFields
```

What a plan's answers carry of its state besides the waves.

<a id="interface-QuestionData"></a>

**`QuestionData`** · `packages/agent-factory/src/answers.ts:154-161` · interface · ×1 files · ×1 uses

```ts
export interface QuestionData
```

What the coder asked its partner, the wave's orchestrator or its supervisor, with `factory_message`.

<a id="interface-ReviewScope"></a>

**`ReviewScope`** · `packages/agent-factory/src/answers.ts:431` · type · ×1 files · ×1 uses

```ts
export type ReviewScope
```

How much of a change a review's diff held, not what its reviewer chose to read.

<a id="interface-ReviewerFigures"></a>

**`ReviewerFigures`** · `packages/agent-factory/src/answers.ts:751-760` · interface · ×1 files · ×2 uses

```ts
export interface ReviewerFigures
```

<a id="interface-RoleInsight"></a>

**`RoleInsight`** · `packages/agent-factory/src/answers.ts:848-861` · interface · ×1 files · ×2 uses

```ts
export interface RoleInsight
```

One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a separate total.

<a id="interface-RoleSum"></a>

**`RoleSum`** · `packages/agent-factory/src/answers.ts:788-793` · interface · ×1 files · ×1 uses

```ts
export interface RoleSum
```

Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and `cost` as `sumKnown`.

<a id="interface-RuntimePart"></a>

**`RuntimePart`** · `packages/agent-factory/src/answers.ts:888` · type · ×1 files · ×10 uses

```ts
export type RuntimePart
```

<a id="interface-ScoutFigures"></a>

**`ScoutFigures`** · `packages/agent-factory/src/answers.ts:761-764` · interface · ×1 files · ×1 uses

```ts
export interface ScoutFigures
```

<a id="interface-ScoutRow"></a>

**`ScoutRow`** · `packages/agent-factory/src/answers.ts:464` · type · ×1 files · ×1 uses

```ts
export type ScoutRow
```

A scout as a view row: `usage` its own calls (cost in dollars, unrounded; null: unknown), `context` the tokens its session holds now.

<a id="interface-ScoutState"></a>

**`ScoutState`** · `packages/agent-factory/src/answers.ts:243` · type · ×1 files · ×4 uses

```ts
export type ScoutState
```

<a id="interface-SummaryWave"></a>

**`SummaryWave`** · `packages/agent-factory/src/answers.ts:1092` · type · ×1 files · ×2 uses

```ts
export type SummaryWave
```

A wave a finding or the costliest list names; `figure`: its own figure in words.

<a id="interface-TASK_ACTIONS"></a>

**`TASK_ACTIONS`** · `packages/agent-factory/src/answers.ts:254` · constant · ×1 files · ×1 uses

```ts
export const TASK_ACTIONS
```

<a id="interface-TaskData"></a>

**`TaskData`** · `packages/agent-factory/src/answers.ts:113-128` · interface · ×1 files · ×2 uses

```ts
export interface TaskData
```

What the `factory-task` entry records of a task.

<a id="interface-TimeShare"></a>

**`TimeShare`** · `packages/agent-factory/src/answers.ts:874` · type · ×1 files · ×2 uses

```ts
export type TimeShare
```

ms and its share (0..1) of the whole it is part of; share null when that whole is 0.

<a id="interface-ToolUse"></a>

**`ToolUse`** · `packages/agent-factory/src/answers.ts:693` · type · ×1 files · ×2 uses

```ts
export type ToolUse
```

One tool's calls by one agent: `outTokens` their arguments written, `inTokens` their results read, both estimated.

<a id="interface-TreeHeader"></a>

**`TreeHeader`** · `packages/agent-factory/src/answers.ts:1328-1335` · interface · ×1 files · ×1 uses

```ts
export interface TreeHeader
```

<a id="interface-TreeMark"></a>

**`TreeMark`** · `packages/agent-factory/src/answers.ts:1288` · type · ×1 files · ×8 uses

```ts
export type TreeMark
```

<a id="interface-TrendPoint"></a>

**`TrendPoint`** · `packages/agent-factory/src/answers.ts:951` · type · ×1 files · ×1 uses

```ts
export type TrendPoint
```

One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks.

<a id="interface-TypeTotal"></a>

**`TypeTotal`** · `packages/agent-factory/src/answers.ts:1353` · type · ×1 files · ×1 uses

```ts
export type TypeTotal
```

<a id="interface-UI_CHECK_RESULTS"></a>

**`UI_CHECK_RESULTS`** · `packages/agent-factory/src/answers.ts:52` · constant · ×1 files · ×3 uses

```ts
export const UI_CHECK_RESULTS
```

<a id="interface-UiCheckResult"></a>

**`UiCheckResult`** · `packages/agent-factory/src/answers.ts:53` · type · ×1 files · ×2 uses

```ts
export type UiCheckResult
```

<a id="interface-WAKE_REASONS"></a>

**`WAKE_REASONS`** · `packages/agent-factory/src/answers.ts:208-230` · constant · ×1 files · ×2 uses

```ts
export const WAKE_REASONS
```

Why a wave's orchestrator was woken for one turn.

<a id="interface-WAVES_LIST_SHORT_PARTS"></a>

**`WAVES_LIST_SHORT_PARTS`** · `packages/agent-factory/src/answers.ts:1282` · constant · ×1 files · ×1 uses

```ts
export const WAVES_LIST_SHORT_PARTS
```

The parts a call gets only by name.

<a id="interface-WaveFlow"></a>

**`WaveFlow`** · `packages/agent-factory/src/answers.ts:795-802` · interface · ×1 files · ×4 uses

```ts
export interface WaveFlow
```

How the wave's time flowed between its tasks and agents.

<a id="interface-WaveListRow"></a>

**`WaveListRow`** · `packages/agent-factory/src/answers.ts:1272` · type · ×1 files · ×1 uses

```ts
export type WaveListRow
```

A wave as one line of a listing: the fields of its `WaveView` that need no text of its work. `origin`: absent in the answer of a release before it.

<a id="interface-WaveParallelism"></a>

**`WaveParallelism`** · `packages/agent-factory/src/answers.ts:914` · type · ×1 files · ×1 uses

```ts
export type WaveParallelism
```

Sum of a wave's rows' known wallMs over its wall time; `coders*` from the table's flow.

<a id="interface-WaveState"></a>

**`WaveState`** · `packages/agent-factory/src/answers.ts:607` · type · ×1 files · ×2 uses

```ts
export type WaveState
```

<a id="interface-WaveTaskState"></a>

**`WaveTaskState`** · `packages/agent-factory/src/answers.ts:606` · type · ×1 files · ×1 uses

```ts
export type WaveTaskState
```

<a id="interface-WavesListPart"></a>

**`WavesListPart`** · `packages/agent-factory/src/answers.ts:1278` · type · ×1 files · ×2 uses

```ts
export type WavesListPart
```

<a id="interface-WavesListParts"></a>

**`WavesListParts`** · `packages/agent-factory/src/answers.ts:1277` · type · ×1 files · ×2 uses

```ts
export type WavesListParts
```

Every part a `waves.list` call can name in `parts`: those of the full answer and three short ones.
- `waveRows`: `waves` as rows; `activeAgents`: the active ones of `agents.rows`; `cost`: `tree.header.cost`

<a id="interface-WorkAction"></a>

**`WorkAction`** · `packages/agent-factory/src/answers.ts:656` · type · ×1 files · ×1 uses

```ts
export type WorkAction
```

What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no node offers it.

<a id="interface-WorkState"></a>

**`WorkState`** · `packages/agent-factory/src/answers.ts:649` · type · ×1 files · ×1 uses

```ts
export type WorkState
```

draft: a plan the owner has not approved. parked: such a plan set aside by the owner.
waiting: starts by itself once every `after` link is fulfilled, or once what `waitingFor` names is there. Also a started
wave whose tasks are done and which only its links keep from its review and merge.
ready: nothing left to wait for, not started yet (short-lived). running: started, not final.
done: a landed plan, a merged wave, a merged task. cancelled: final without result.
stuck: does not go on by itself (a failed landing, a refused start, a blocked wave, a blocked task, or waiting
behind a dependency that is cancelled, deleted or stuck).

<a id="interface-WorkspaceActionName"></a>

**`WorkspaceActionName`** · `packages/agent-factory/src/answers.ts:1384` · type · ×1 files · ×2 uses

```ts
export type WorkspaceActionName
```

<a id="interface-ErrorRow"></a>

**`ErrorRow`** · `packages/agent-factory/src/answers.ts:931` · type · ×0 files · ×0 uses

```ts
export type ErrorRow
```

<a id="interface-GATE_KINDS"></a>

**`GATE_KINDS`** · `packages/agent-factory/src/answers.ts:866` · constant · ×0 files · ×0 uses

```ts
export const GATE_KINDS
```

`merge_batch`: one run for several merges of the queue, recorded for the merge that ran it.

<a id="interface-GatePhase"></a>

**`GatePhase`** · `packages/agent-factory/src/answers.ts:107` · type · ×0 files · ×0 uses

```ts
export type GatePhase
```

<a id="interface-GraphAgent"></a>

**`GraphAgent`** · `packages/agent-factory/src/answers.ts:626` · type · ×0 files · ×0 uses

```ts
export type GraphAgent
```

An agent node's launch (null while none is recorded), first-request cache share and its `contexts.get` handle.

<a id="interface-GraphTokens"></a>

**`GraphTokens`** · `packages/agent-factory/src/answers.ts:620` · type · ×0 files · ×0 uses

```ts
export type GraphTokens
```

`input` the uncached input: the four never overlap.

<a id="interface-PROVIDER_EVENT_KINDS"></a>

**`PROVIDER_EVENT_KINDS`** · `packages/agent-factory/src/answers.ts:868` · constant · ×0 files · ×0 uses

```ts
export const PROVIDER_EVENT_KINDS
```

<a id="interface-REVIEW_SCOPES"></a>

**`REVIEW_SCOPES`** · `packages/agent-factory/src/answers.ts:424-429` · constant · ×0 files · ×0 uses

```ts
export const REVIEW_SCOPES
```

<a id="interface-ROUND_TRIGGERS"></a>

**`ROUND_TRIGGERS`** · `packages/agent-factory/src/answers.ts:685` · constant · ×0 files · ×0 uses

```ts
export const ROUND_TRIGGERS
```

What opened a task's round.

<a id="interface-Roles"></a>

**`Roles`** · `packages/agent-factory/src/answers.ts:197` · type · ×0 files · ×0 uses

```ts
export type Roles
```

<a id="interface-TaskViewRound"></a>

**`TaskViewRound`** · `packages/agent-factory/src/answers.ts:87-91` · interface · ×0 files · ×0 uses

```ts
export interface TaskViewRound
```

A round of a task and the agents it ran with (`TaskView.rounds`).

<a id="interface-TierModels"></a>

**`TierModels`** · `packages/agent-factory/src/answers.ts:196` · type · ×0 files · ×0 uses

```ts
export type TierModels
```

<a id="interface-TimelineData"></a>

**`TimelineData`** · `packages/agent-factory/src/answers.ts:163-173` · interface · ×0 files · ×0 uses

```ts
export interface TimelineData
```

`coder` and `user`: the text of a message; the others carry the `factory-*` entry's data unchanged.

<a id="interface-TreeCount"></a>

**`TreeCount`** · `packages/agent-factory/src/answers.ts:1290` · type · ×0 files · ×0 uses

```ts
export type TreeCount
```

`<done>/<total> tasks` or `<done>/<total> specifications`.

<a id="interface-TreeRowKind"></a>

**`TreeRowKind`** · `packages/agent-factory/src/answers.ts:1285` · type · ×0 files · ×0 uses

```ts
export type TreeRowKind
```

<a id="interface-TreeRowType"></a>

**`TreeRowType`** · `packages/agent-factory/src/answers.ts:1287` · type · ×0 files · ×0 uses

```ts
export type TreeRowType
```

The type column: an agent's role, or the stage of a row that is no single agent.

<a id="interface-WorkKind"></a>

**`WorkKind`** · `packages/agent-factory/src/answers.ts:639` · type · ×0 files · ×0 uses

```ts
export type WorkKind
```

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `packages/agent-factory/src/answers.ts:1370-1377` · interface · ×0 files · ×0 uses

```ts
export interface WorkspaceConflict
```
