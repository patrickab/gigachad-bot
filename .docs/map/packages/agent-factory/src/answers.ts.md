# `packages/agent-factory/src/answers.ts`

Defines the data types of the factory's published answers: tasks, waves, plans, brainstorms, insights, releases.

Clients such as gigachad-bot read these answers and need their types without pulling in the factory's code. The factory's own modules import the same definitions from here, so both sides share one vocabulary for tasks, waves (groups of tasks landed together), plans, agents and their costs. It also holds the rule for task and wave titles, so a client can check a title before it sends it.

Provides:
- One type definition per published answer, shared by the factory's modules and outside clients, the task view, timeline, release status and resolved settings among them
- The data of each kind of timeline entry, which is also what the factory's task session entries of that kind hold
- The version number of the versioned answers, by which a client recognises a break
- The closed lists of states, task actions, roles, model tiers and event kinds, several as runtime constants
- The names of the parts a wave listing can be asked for
- The one pattern of a conventional commit subject, which the factory requires of a task or wave title

Invariants:
- It imports nothing, so a client type-checks it without Bun, node or Pi types
- A removed or retyped key path of an answer raises its version; answer-shapes.json holds the committed shapes
- A break of brainstorm.get raises waves.list too, which nests it
- In the insights answer an unknown cost or wall time is null, not 0; a role's token and call counts read 0 when its agents have no session figures

Facts:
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
- A wave's declaration stores how its agents run (`way`, absent in older records: `pi`), which a `WaveView` leaves out
- A work graph node carries `waitingFor` only for a waiting wave or task that waits for no `after` link

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../scripts/compare-ways.ts.md)
- [`packages/agent-factory/src/actions/action.ts`](actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-contexts.ts`](actions/actions-contexts.ts.md)
- [`packages/agent-factory/src/actions/actions-map.ts`](actions/actions-map.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/wave-flow.ts`](agents/wave-flow.ts.md)
- [`packages/agent-factory/src/answer-samples.ts`](answer-samples.ts.md)
- [`packages/agent-factory/src/base/control-group.ts`](base/control-group.ts.md)
- [`packages/agent-factory/src/base/decision-ask.ts`](base/decision-ask.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](base/engine.ts.md)
- [`packages/agent-factory/src/base/machine-sampler.ts`](base/machine-sampler.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](base/machine-usage.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](base/util.ts.md)
- [`packages/agent-factory/src/central/land.ts`](central/land.ts.md)
- [`packages/agent-factory/src/core.ts`](core.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](notify/notify.ts.md)
- [`packages/agent-factory/src/pi/brainstorm-session.ts`](pi/brainstorm-session.ts.md)
- [`packages/agent-factory/src/pi/defaults-command.ts`](pi/defaults-command.ts.md)
- [`packages/agent-factory/src/pi/feedback-tool.ts`](pi/feedback-tool.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](pi/reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](pi/scout-tool.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](pi/task-detail-tui.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](plan/architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](plan/brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](plan/feedback.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan/plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](plan/plan-views.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](plan/work-graph.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](pool/agent-usage.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/core-sizes.ts`](pool/core-sizes.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](stats/insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](stats/insights-machine.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](stats/insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](stats/insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-specs.ts`](stats/insights-specs.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](stats/insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights-task-times.ts`](stats/insights-task-times.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](stats/plan-report.ts.md)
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
- [`packages/agent-factory/src/task/state.ts`](task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](task/tasks.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](task/thread-task.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](task/tool-outbox.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](views/cards.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/session-widget.ts`](views/session-widget.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](views/task-detail.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](views/view-fixtures.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](views/view-rows.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](wave/role-figures.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](wave/scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](wave/wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](wave/wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave/wave-store.ts.md)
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
| [`WaveView`](#interface-WaveView) | interface | ×19 | ×62 | A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks. | `packages/agent-factory/src/answers.ts:212-265` |
| [`State`](#interface-State) | type | ×18 | ×42 | `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a task… | `packages/agent-factory/src/answers.ts:22` |
| [`WaveStage`](#interface-WaveStage) | type | ×18 | ×40 |  | `packages/agent-factory/src/answers.ts:132` |
| [`AgentLaunch`](#interface-AgentLaunch) | interface | ×14 | ×25 | One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed. | `packages/agent-factory/src/answers.ts:36-42` |
| [`Usage`](#interface-Usage) | type | ×14 | ×47 | Tokens and cost (dollars) of model calls; `input` is uncached input tokens. | `packages/agent-factory/src/answers.ts:106` |
| [`AgentType`](#interface-AgentType) | type | ×12 | ×29 |  | `packages/agent-factory/src/answers.ts:419` |
| [`PlanState`](#interface-PlanState) | interface | ×12 | ×56 |  | `packages/agent-factory/src/answers.ts:282-302` |
| [`TaskRole`](#interface-TaskRole) | type | ×12 | ×18 |  | `packages/agent-factory/src/answers.ts:93` |
| [`WaveDeclaration`](#interface-WaveDeclaration) | interface | ×11 | ×26 | Line 1 of a wave's file. `base`: the commit the wave branched from; `origin`: the declaring Pi session's id. `after`:… | `packages/agent-factory/src/answers.ts:152-182` |
| [`TASK_ROLES`](#interface-TASK_ROLES) | constant | ×9 | ×14 | Which system prompt a task's agent starts with; absent: coder. | `packages/agent-factory/src/answers.ts:92` |
| [`Tier`](#interface-Tier) | type | ×9 | ×28 |  | `packages/agent-factory/src/answers.ts:96` |
| [`BrainstormLook`](#interface-BrainstormLook) | type | ×8 | ×17 |  | `packages/agent-factory/src/answers.ts:360` |
| [`Finding`](#interface-Finding) | interface | ×8 | ×21 |  | `packages/agent-factory/src/answers.ts:43-50` |
| [`MachineUsage`](#interface-MachineUsage) | type | ×8 | ×24 | Every figure is null when it could not be measured. | `packages/agent-factory/src/answers.ts:692-699` |
| [`AgentRow`](#interface-AgentRow) | interface | ×7 | ×31 | One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it. | `packages/agent-factory/src/answers.ts:896-912` |
| [`StoredSettings`](#interface-StoredSettings) | type | ×7 | ×15 | Settings as stored or given: every key optional. | `packages/agent-factory/src/answers.ts:102` |
| [`Unknown`](#interface-Unknown) | interface | ×7 | ×13 | Data a derivation could not know; `why`: one line. | `packages/agent-factory/src/answers.ts:890-894` |
| [`WorkspaceView`](#interface-WorkspaceView) | type | ×7 | ×23 | The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`. | `packages/agent-factory/src/answers.ts:1056-1106` |
| [`ANSWER_VERSIONS`](#interface-ANSWER_VERSIONS) | constant | ×6 | ×10 | The current version of each published answer; a break of `brainstorm.get` raises `waves.list` too, which nests it. | `packages/agent-factory/src/answers.ts:11` |
| [`AgentRun`](#interface-AgentRun) | interface | ×6 | ×19 | One agent, wherever it ran (contract `metrics`). | `packages/agent-factory/src/answers.ts:554-575` |
| [`CommandFact`](#interface-CommandFact) | type | ×6 | ×14 | One measured command. | `packages/agent-factory/src/answers.ts:707-720` |
| [`DecisionAsk`](#interface-DecisionAsk) | type | ×6 | ×10 | The structured fields of an ask to the supervisor. `default`: the label of the option taken when nobody answers. | `packages/agent-factory/src/answers.ts:128` |
| [`Insights`](#interface-Insights) | interface | ×6 | ×11 | The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave,… | `packages/agent-factory/src/answers.ts:850-888` |
| [`MODEL_ROLES`](#interface-MODEL_ROLES) | constant | ×6 | ×6 |  | `packages/agent-factory/src/answers.ts:97` |
| [`AgentWay`](#interface-AgentWay) | type | ×5 | ×16 | How an agent runs: an assignment of a warm Pi in a pi-slot host, or a session of harness-bridge's engine. | `packages/agent-factory/src/answers.ts:143` |
| [`BrainstormRecordName`](#interface-BrainstormRecordName) | type | ×5 | ×17 |  | `packages/agent-factory/src/answers.ts:358` |
| [`PlanSpecification`](#interface-PlanSpecification) | interface | ×5 | ×13 | One brainstorm specification of the plan, as stored on its record; ids `specification-&lt;n>`. | `packages/agent-factory/src/answers.ts:334-345` |
| [`PlanView`](#interface-PlanView) | interface | ×5 | ×18 | A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.… | `packages/agent-factory/src/answers.ts:308-315` |
| [`Settings`](#interface-Settings) | interface | ×5 | ×8 |  | `packages/agent-factory/src/answers.ts:24-34` |
| [`Timeout`](#interface-Timeout) | type | ×5 | ×9 | A limit a step ran into: what timed out, after how long. | `packages/agent-factory/src/answers.ts:108` |
| [`UiCheck`](#interface-UiCheck) | interface | ×5 | ×11 | One check a reviewer ran (or could not run) in the task's running preview; it never rejects on its own. | `packages/agent-factory/src/answers.ts:54-62` |
| [`WaveDependency`](#interface-WaveDependency) | interface | ×5 | ×9 | A cross-repository dependency of a plan wave: the primary checkout of the other repository and the full sha it is… | `packages/agent-factory/src/answers.ts:145` |
| [`WaveReason`](#interface-WaveReason) | type | ×5 | ×9 |  | `packages/agent-factory/src/answers.ts:133` |
| [`WaveTable`](#interface-WaveTable) | interface | ×5 | ×9 |  | `packages/agent-factory/src/answers.ts:540-552` |
| [`WaveTableRow`](#interface-WaveTableRow) | interface | ×5 | ×14 | One agent of a wave. | `packages/agent-factory/src/answers.ts:503-523` |
| [`BRAINSTORM_RECORDS`](#interface-BRAINSTORM_RECORDS) | constant | ×4 | ×10 |  | `packages/agent-factory/src/answers.ts:357` |
| [`BrainstormAnswer`](#interface-BrainstormAnswer) | type | ×4 | ×5 | The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs, its relation graph and the… | `packages/agent-factory/src/answers.ts:936` |
| [`FINAL_SCOUT_STATES`](#interface-FINAL_SCOUT_STATES) | constant | ×4 | ×7 |  | `packages/agent-factory/src/answers.ts:122` |
| [`MachineSample`](#interface-MachineSample) | type | ×4 | ×9 | The whole machine at one moment. `heavy`: the group of all measured commands; `agents`: everything else the factory… | `packages/agent-factory/src/answers.ts:722-732` |
| [`MergeData`](#interface-MergeData) | interface | ×4 | ×5 |  | `packages/agent-factory/src/answers.ts:72-80` |
| [`MinorFinding`](#interface-MinorFinding) | interface | ×4 | ×5 | A minor finding as stored (`TaskView.minors`, `WaveView.minors`): never starts a round, kept with its review's round. | `packages/agent-factory/src/answers.ts:64-71` |
| [`OrchestratorView`](#interface-OrchestratorView) | interface | ×4 | ×4 | A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of… | `packages/agent-factory/src/answers.ts:917-934` |
| [`PlanAnswer`](#interface-PlanAnswer) | type | ×4 | ×7 | The answer of `plans.get`. `standing`: where the whole plan stands over all its repositories, as its node in… | `packages/agent-factory/src/answers.ts:353` |
| [`TIERS`](#interface-TIERS) | constant | ×4 | ×7 | The model tiers a project names; `roles` say which role runs on which. | `packages/agent-factory/src/answers.ts:95` |
| [`TaskTime`](#interface-TaskTime) | type | ×4 | ×11 | Where a task's time went, ms, each null when its source recorded nothing; the parts need not sum to its duration. | `packages/agent-factory/src/answers.ts:808-825` |
| [`WavesListAnswer`](#interface-WavesListAnswer) | type | ×4 | ×5 | The answer of `waves.list`. | `packages/agent-factory/src/answers.ts:943` |
| [`WorkspacesListAnswer`](#interface-WorkspacesListAnswer) | type | ×4 | ×5 | The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s. | `packages/agent-factory/src/answers.ts:1108` |
| [`AgentTable`](#interface-AgentTable) | interface | ×3 | ×5 |  | `packages/agent-factory/src/answers.ts:1017-1025` |
| [`CONTEXT_PART_KINDS`](#interface-CONTEXT_PART_KINDS) | constant | ×3 | ×5 | Every kind of part in an agent's first context. | `packages/agent-factory/src/answers.ts:600` |
| [`CoderTime`](#interface-CoderTime) | interface | ×3 | ×8 | Where a coder's or documenter's time went by its session, kept with the wave because session files do not outlive it. | `packages/agent-factory/src/answers.ts:467-478` |
| [`CommandInsight`](#interface-CommandInsight) | type | ×3 | ×5 | The runs of one command on one machine in the window. A sum is over the runs whose figure is known and null when none… | `packages/agent-factory/src/answers.ts:737-754` |
| [`CommandUse`](#interface-CommandUse) | type | ×3 | ×3 | What a heavy command is. | `packages/agent-factory/src/answers.ts:703` |
| [`ContextPartKind`](#interface-ContextPartKind) | type | ×3 | ×9 |  | `packages/agent-factory/src/answers.ts:601` |
| [`CoreBooking`](#interface-CoreBooking) | type | ×3 | ×4 | The wait for cores before a command. | `packages/agent-factory/src/answers.ts:705` |
| [`FactoryTree`](#interface-FactoryTree) | interface | ×3 | ×3 |  | `packages/agent-factory/src/answers.ts:1009-1016` |
| [`FiveNumbers`](#interface-FiveNumbers) | type | ×3 | ×3 | Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default). | `packages/agent-factory/src/answers.ts:579` |
| [`GraphNode`](#interface-GraphNode) | type | ×3 | ×19 | `state`: a wave's stage, a task's state, an agent's status; null for a brainstorm record. `cost` (dollars, unrounded)… | `packages/agent-factory/src/answers.ts:381` |
| [`InsightTask`](#interface-InsightTask) | type | ×3 | ×6 | A task of the scope that left `pending`. `cost`: its own runs and its scouts', its reviews not counted; `rounds`: 0… | `packages/agent-factory/src/answers.ts:581` |
| [`MachineInsight`](#interface-MachineInsight) | type | ×3 | ×5 |  | `packages/agent-factory/src/answers.ts:773-789` |
| [`ModelRole`](#interface-ModelRole) | type | ×3 | ×6 |  | `packages/agent-factory/src/answers.ts:98` |
| [`NoteData`](#interface-NoteData) | interface | ×3 | ×6 | A coder's note (`factory_note`); `task`: the wave task a handover goes to. | `packages/agent-factory/src/answers.ts:82-88` |
| [`PointsSummary`](#interface-PointsSummary) | interface | ×3 | ×5 | The counts of a merged wave's points (`points` event, `WaveFold.points`). | `packages/agent-factory/src/answers.ts:269-278` |
| [`ProviderEventKind`](#interface-ProviderEventKind) | type | ×3 | ×5 |  | `packages/agent-factory/src/answers.ts:606` |
| [`RoundTrigger`](#interface-RoundTrigger) | type | ×3 | ×6 |  | `packages/agent-factory/src/answers.ts:423` |
| [`SessionFigures`](#interface-SessionFigures) | interface | ×3 | ×9 | What an agent's session files give, summed over its sessions. | `packages/agent-factory/src/answers.ts:432-453` |
| [`SlotWait`](#interface-SlotWait) | type | ×3 | ×3 | What a runner waits for: cores of the machine's budget (`core-budget.ts`) or a pi-slot. | `packages/agent-factory/src/answers.ts:124` |
| [`SpecificationContracts`](#interface-SpecificationContracts) | type | ×3 | ×7 |  | `packages/agent-factory/src/answers.ts:303` |
| [`Spread`](#interface-Spread) | type | ×3 | ×3 | Median and 95th percentile of the known values (linear interpolation, as `FiveNumbers`); null without one. | `packages/agent-factory/src/answers.ts:735` |
| [`THINKING_LEVELS`](#interface-THINKING_LEVELS) | constant | ×3 | ×3 | The thinking levels of a wave's orchestrator, lowest first. | `packages/agent-factory/src/answers.ts:140` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×3 | ×4 |  | `packages/agent-factory/src/answers.ts:141` |
| [`TreeRow`](#interface-TreeRow) | interface | ×3 | ×33 |  | `packages/agent-factory/src/answers.ts:967-1000` |
| [`UsageSum`](#interface-UsageSum) | type | ×3 | ×3 | `MachineUsage` of several launches or commands: CPU fields summed over the known, peaks the highest known, each null… | `packages/agent-factory/src/answers.ts:756` |
| [`WaveOverrides`](#interface-WaveOverrides) | type | ×3 | ×4 | The settings `waves.start` got, stored with the wave. Its tasks start with `models` and `maxRounds` from them, `branch`… | `packages/agent-factory/src/answers.ts:138` |
| [`WaveReview`](#interface-WaveReview) | type | ×3 | ×5 |  | `packages/agent-factory/src/answers.ts:183-197` |
| [`Window`](#interface-Window) | type | ×3 | ×4 | Which plans the per-task numbers span: `all` and `listed` every plan given (`listed`: a listing's window of `ms`),… | `packages/agent-factory/src/answers.ts:1028` |
| [`WorkLink`](#interface-WorkLink) | type | ×3 | ×4 | `fulfilled`: the dependency no longer holds the node back. `reason`: the text stored with a plan's link; null without… | `packages/agent-factory/src/answers.ts:394` |
| [`WorkspaceState`](#interface-WorkspaceState) | type | ×3 | ×7 |  | `packages/agent-factory/src/answers.ts:1054` |
| [`ArchitectView`](#interface-ArchitectView) | interface | ×2 | ×3 | The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file; `time`… | `packages/agent-factory/src/answers.ts:320-330` |
| [`CoderFigures`](#interface-CoderFigures) | interface | ×2 | ×3 |  | `packages/agent-factory/src/answers.ts:454-465` |
| [`ErrorLog`](#interface-ErrorLog) | type | ×2 | ×3 | Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider`… | `packages/agent-factory/src/answers.ts:670-675` |
| [`FEEDBACK_KINDS`](#interface-FEEDBACK_KINDS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/answers.ts:109` |
| [`FeedbackEntry`](#interface-FeedbackEntry) | interface | ×2 | ×4 |  | `packages/agent-factory/src/answers.ts:111-120` |
| [`FolderWaits`](#interface-FolderWaits) | type | ×2 | ×3 | Per role with a `slot_wait` span in scope: how long its launches waited for their folder. `peakInUse` and `cap`: the… | `packages/agent-factory/src/answers.ts:666` |
| [`GateKind`](#interface-GateKind) | type | ×2 | ×3 |  | `packages/agent-factory/src/answers.ts:604` |
| [`GraphSpan`](#interface-GraphSpan) | type | ×2 | ×3 | ISO times; `end` null while it runs or does not rest, never earlier than `start`. | `packages/agent-factory/src/answers.ts:366` |
| [`InsightOutlier`](#interface-InsightOutlier) | type | ×2 | ×4 | An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `&lt;type>:&lt;id>`… | `packages/agent-factory/src/answers.ts:583` |
| [`InsightSummary`](#interface-InsightSummary) | type | ×2 | ×2 | What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`. | `packages/agent-factory/src/answers.ts:833-848` |
| [`LaunchComposition`](#interface-LaunchComposition) | type | ×2 | ×2 | Launch contexts of a role: chars summed over `launches`, `share` of their sum. | `packages/agent-factory/src/answers.ts:614` |
| [`MapCoverage`](#interface-MapCoverage) | type | ×2 | ×3 | File counts of a repository's map by state. | `packages/agent-factory/src/answers.ts:608` |
| [`OrchestrationOverhead`](#interface-OrchestrationOverhead) | type | ×2 | ×2 | Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to… | `packages/agent-factory/src/answers.ts:645-648` |
| [`ParallelismInsight`](#interface-ParallelismInsight) | type | ×2 | ×2 |  | `packages/agent-factory/src/answers.ts:652` |
| [`PerTask`](#interface-PerTask) | interface | ×2 | ×1 | Per done task of the window's plans, each over the same tasks: `cost` and `time` the means of the tasks' own,… | `packages/agent-factory/src/answers.ts:1033-1041` |
| [`PressurePoint`](#interface-PressurePoint) | type | ×2 | ×5 | One of at most 120 equal spans of the window; a span without a sample is left out. Shares are the span's means, 0..1. | `packages/agent-factory/src/answers.ts:760-772` |
| [`RUNTIME_PARTS`](#interface-RUNTIME_PARTS) | constant | ×2 | ×6 | A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`. | `packages/agent-factory/src/answers.ts:624` |
| [`RoleContext`](#interface-RoleContext) | type | ×2 | ×4 | Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no… | `packages/agent-factory/src/answers.ts:616-621` |
| [`RoleWaiting`](#interface-RoleWaiting) | type | ×2 | ×2 | waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first. | `packages/agent-factory/src/answers.ts:660` |
| [`RuntimeBreakdown`](#interface-RuntimeBreakdown) | type | ×2 | ×5 |  | `packages/agent-factory/src/answers.ts:628-634` |
| [`RuntimeInsight`](#interface-RuntimeInsight) | type | ×2 | ×2 | `breakdown` null: the wave predates the run facts; `total`: the covered waves' breakdowns summed, null: none covered. | `packages/agent-factory/src/answers.ts:636-639` |
| [`SettingsSource`](#interface-SettingsSource) | type | ×2 | ×2 | Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch. | `packages/agent-factory/src/answers.ts:104` |
| [`Severity`](#interface-Severity) | type | ×2 | ×5 |  | `packages/agent-factory/src/answers.ts:23` |
| [`SpecificationOutcome`](#interface-SpecificationOutcome) | type | ×2 | ×4 | A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null… | `packages/agent-factory/src/answers.ts:678-684` |
| [`SpecificationState`](#interface-SpecificationState) | type | ×2 | ×3 | `waves`: the tags of the plan's waves that name the specification, oldest first. `cost`: the sum of their known costs… | `packages/agent-factory/src/answers.ts:349` |
| [`SubjectUsage`](#interface-SubjectUsage) | type | ×2 | ×2 | What worked for one subject: its agents' launches and its measured commands. | `packages/agent-factory/src/answers.ts:758` |
| [`TaskRound`](#interface-TaskRound) | type | ×2 | ×5 | One round of a task; cost in dollars. Its times and cost come from `CoderTime`, null for a wave kept without it. | `packages/agent-factory/src/answers.ts:792-806` |
| [`ToolFailures`](#interface-ToolFailures) | type | ×2 | ×2 | Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures. | `packages/agent-factory/src/answers.ts:655` |
| [`ToolInputShare`](#interface-ToolInputShare) | type | ×2 | ×2 | Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first. | `packages/agent-factory/src/answers.ts:642` |
| [`ToolProbes`](#interface-ToolProbes) | type | ×2 | ×2 | Probes of a tool, from the tool-failure logs. | `packages/agent-factory/src/answers.ts:657` |
| [`UI_CHECK_RESULTS`](#interface-UI_CHECK_RESULTS) | constant | ×2 | ×3 |  | `packages/agent-factory/src/answers.ts:51` |
| [`UsageSubject`](#interface-UsageSubject) | type | ×2 | ×4 | Whom a command or agent works for; every field null when unknown. | `packages/agent-factory/src/answers.ts:701` |
| [`WAVES_LIST_FULL_PARTS`](#interface-WAVES_LIST_FULL_PARTS) | constant | ×2 | ×2 | The parts of the full answer, which a call without `parts` gets. | `packages/agent-factory/src/answers.ts:953` |
| [`WaveGate`](#interface-WaveGate) | type | ×2 | ×4 | `flaky`: the failing test names (else the commands) of the steps that failed and then passed on their rerun; absent… | `packages/agent-factory/src/answers.ts:201` |
| [`WaveMerge`](#interface-WaveMerge) | type | ×2 | ×3 | The commit range that reached the target: the wave's one commit, `to`, with `ref`, the ref that keeps its task commits,… | `packages/agent-factory/src/answers.ts:206` |
| [`WaveState`](#interface-WaveState) | type | ×2 | ×2 |  | `packages/agent-factory/src/answers.ts:351` |
| [`WaveTime`](#interface-WaveTime) | type | ×2 | ×2 | Wall time in ms. Parallel tasks sum, so the parts may exceed `total` (from its first `building` to its end or now). | `packages/agent-factory/src/answers.ts:267` |
| [`WaveUpdate`](#interface-WaveUpdate) | type | ×2 | ×2 | One `update` event as `waves.get` shows it: the task's `key` (null: the wave's own) and the fields it changed. | `packages/agent-factory/src/answers.ts:208` |
| [`WavesListPartsAnswer`](#interface-WavesListPartsAnswer) | type | ×2 | ×3 | The answer of `waves.list` with `parts`: `version` and the parts named, any other absent. | `packages/agent-factory/src/answers.ts:957` |
| [`WorkGraph`](#interface-WorkGraph) | type | ×2 | ×2 |  | `packages/agent-factory/src/answers.ts:415` |
| [`WorkNode`](#interface-WorkNode) | type | ×2 | ×10 |  | `packages/agent-factory/src/answers.ts:397-414` |
| [`WorkspaceSync`](#interface-WorkspaceSync) | type | ×2 | ×4 | The answer of `workspaces.sync`; `reinstalled`: the package directories reinstalled. | `packages/agent-factory/src/answers.ts:1110` |
| [`ArchitectTurnView`](#interface-ArchitectTurnView) | type | ×1 | ×1 | `specifications`: a done turn's contracts per specification, else empty. | `packages/agent-factory/src/answers.ts:332` |
| [`BrainstormGraph`](#interface-BrainstormGraph) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:382` |
| [`BrainstormItem`](#interface-BrainstormItem) | type | ×1 | ×3 | A brainstorm record's item as memory-store stores it: its record's fields beside these. | `packages/agent-factory/src/answers.ts:13` |
| [`BrainstormLog`](#interface-BrainstormLog) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:359` |
| [`COMMIT_TITLE_RE`](#interface-COMMIT_TITLE_RE) | constant | ×1 | ×1 | A conventional commit subject: the form the title of a task or wave must have. | `packages/agent-factory/src/answers.ts:90` |
| [`DecisionOption`](#interface-DecisionOption) | type | ×1 | ×1 | One way to decide an ask; exactly one option of an ask is `recommended: true`. | `packages/agent-factory/src/answers.ts:126` |
| [`GateTime`](#interface-GateTime) | type | ×1 | ×2 | Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those… | `packages/agent-factory/src/answers.ts:627` |
| [`GraphCommit`](#interface-GraphCommit) | type | ×1 | ×1 | A merged task's commit: git's short hash and its subject line. | `packages/agent-factory/src/answers.ts:368` |
| [`GraphNodeKind`](#interface-GraphNodeKind) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:361` |
| [`GraphStatus`](#interface-GraphStatus) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:362` |
| [`InputTokens`](#interface-InputTokens) | type | ×1 | ×1 | Input tokens by kind, as reported; `uncached` is `Usage.input`. | `packages/agent-factory/src/answers.ts:428` |
| [`InsightDay`](#interface-InsightDay) | type | ×1 | ×1 | The waves begun on one UTC day (`YYYY-MM-DD`). `tasks`: merged; `sentBackShare`: of the tasks with recorded rounds,… | `packages/agent-factory/src/answers.ts:831` |
| [`InsightFinding`](#interface-InsightFinding) | type | ×1 | ×8 | One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline;… | `packages/agent-factory/src/answers.ts:829` |
| [`InsightLane`](#interface-InsightLane) | type | ×1 | ×1 | One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown. | `packages/agent-factory/src/answers.ts:686` |
| [`MAP_VIEW_ROLES`](#interface-MAP_VIEW_ROLES) | constant | ×1 | ×1 | `orchestrator` stands for the orchestrator and the architect, `coder` for every role launched on a task's paths. | `packages/agent-factory/src/answers.ts:1115` |
| [`MapAgentView`](#interface-MapAgentView) | interface | ×1 | ×1 | `note` only when the map cannot be read: then `parts` is empty. | `packages/agent-factory/src/answers.ts:1122-1130` |
| [`MapPartKind`](#interface-MapPartKind) | type | ×1 | ×1 | `always`: in every launch context of the role; `on-demand`: in a launch whose goal or task names the directory. | `packages/agent-factory/src/answers.ts:1118` |
| [`MapViewPart`](#interface-MapViewPart) | type | ×1 | ×2 | One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always… | `packages/agent-factory/src/answers.ts:1120` |
| [`MapViewRole`](#interface-MapViewRole) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:1116` |
| [`OrchestratorFigures`](#interface-OrchestratorFigures) | interface | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:479-487` |
| [`OutputTokens`](#interface-OutputTokens) | type | ×1 | ×1 | Output tokens by kind. `reasoning`: as the provider reported it (`usage.reasoning`, 0 when absent); `toolArguments`:… | `packages/agent-factory/src/answers.ts:426` |
| [`PLAN_MAP_KEYS`](#interface-PLAN_MAP_KEYS) | constant | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:964` |
| [`PlanMap`](#interface-PlanMap) | type | ×1 | ×3 | A plan's map numbers, summed over its stores' map reports. | `packages/agent-factory/src/answers.ts:966` |
| [`PlanStageFields`](#interface-PlanStageFields) | type | ×1 | ×2 | What a plan's answers carry of its state besides the waves. | `packages/agent-factory/src/answers.ts:347` |
| [`ReviewerFigures`](#interface-ReviewerFigures) | interface | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:488-497` |
| [`RoleInsight`](#interface-RoleInsight) | interface | ×1 | ×2 | One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a… | `packages/agent-factory/src/answers.ts:585-598` |
| [`RoleSum`](#interface-RoleSum) | interface | ×1 | ×1 | Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and… | `packages/agent-factory/src/answers.ts:525-530` |
| [`Roles`](#interface-Roles) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:100` |
| [`RuntimePart`](#interface-RuntimePart) | type | ×1 | ×10 |  | `packages/agent-factory/src/answers.ts:625` |
| [`ScoutFigures`](#interface-ScoutFigures) | interface | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:498-501` |
| [`ScoutRow`](#interface-ScoutRow) | type | ×1 | ×1 | A scout as a view row: `usage` its own calls (cost in dollars, unrounded; null: unknown), `context` the tokens its… | `packages/agent-factory/src/answers.ts:210` |
| [`ScoutState`](#interface-ScoutState) | type | ×1 | ×4 |  | `packages/agent-factory/src/answers.ts:121` |
| [`SummaryWave`](#interface-SummaryWave) | type | ×1 | ×2 | A wave a finding or the costliest list names; `figure`: its own figure in words. | `packages/agent-factory/src/answers.ts:827` |
| [`TierModels`](#interface-TierModels) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:99` |
| [`TimeShare`](#interface-TimeShare) | type | ×1 | ×2 | ms and its share (0..1) of the whole it is part of; share null when that whole is 0. | `packages/agent-factory/src/answers.ts:611` |
| [`ToolUse`](#interface-ToolUse) | type | ×1 | ×2 | One tool's calls by one agent: `outTokens` their arguments written, `inTokens` their results read, both estimated. | `packages/agent-factory/src/answers.ts:430` |
| [`TreeHeader`](#interface-TreeHeader) | interface | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:1001-1008` |
| [`TreeMark`](#interface-TreeMark) | type | ×1 | ×8 |  | `packages/agent-factory/src/answers.ts:961` |
| [`TrendPoint`](#interface-TrendPoint) | type | ×1 | ×1 | One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks. | `packages/agent-factory/src/answers.ts:688` |
| [`TypeTotal`](#interface-TypeTotal) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:1026` |
| [`UiCheckResult`](#interface-UiCheckResult) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:52` |
| [`WAVES_LIST_SHORT_PARTS`](#interface-WAVES_LIST_SHORT_PARTS) | constant | ×1 | ×1 | The parts a call gets only by name. | `packages/agent-factory/src/answers.ts:955` |
| [`WaveFlow`](#interface-WaveFlow) | interface | ×1 | ×4 | How the wave's time flowed between its tasks and agents. | `packages/agent-factory/src/answers.ts:532-539` |
| [`WaveListRow`](#interface-WaveListRow) | type | ×1 | ×1 | A wave as one line of a listing: the fields of its `WaveView` that need no text of its work. | `packages/agent-factory/src/answers.ts:945` |
| [`WaveParallelism`](#interface-WaveParallelism) | type | ×1 | ×1 | Sum of a wave's rows' known wallMs over its wall time; `coders*` from the table's flow. | `packages/agent-factory/src/answers.ts:651` |
| [`WaveTaskState`](#interface-WaveTaskState) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:350` |
| [`WavesListPart`](#interface-WavesListPart) | type | ×1 | ×2 |  | `packages/agent-factory/src/answers.ts:951` |
| [`WavesListParts`](#interface-WavesListParts) | type | ×1 | ×2 | Every part a `waves.list` call can name in `parts`: those of the full answer and three short ones. | `packages/agent-factory/src/answers.ts:950` |
| [`WorkAction`](#interface-WorkAction) | type | ×1 | ×1 | What the owner may do to the node now through `brainstorm.call` (contract plan-links). | `packages/agent-factory/src/answers.ts:396` |
| [`WorkState`](#interface-WorkState) | type | ×1 | ×2 | draft: a plan the owner has not approved. parked: such a plan set aside by the owner. waiting: starts by itself once… | `packages/agent-factory/src/answers.ts:392` |
| [`ErrorRow`](#interface-ErrorRow) | type | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:668` |
| [`FeedbackKind`](#interface-FeedbackKind) | type | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:110` |
| [`GATE_KINDS`](#interface-GATE_KINDS) | constant | ×0 | ×0 | `merge_batch`: one run for several merges of the queue, recorded for the merge that ran it. | `packages/agent-factory/src/answers.ts:603` |
| [`GraphAgent`](#interface-GraphAgent) | type | ×0 | ×0 | An agent node's launch (null while none is recorded), first-request cache share and its `contexts.get` handle. | `packages/agent-factory/src/answers.ts:370` |
| [`GraphTokens`](#interface-GraphTokens) | type | ×0 | ×0 | `input` the uncached input: the four never overlap. | `packages/agent-factory/src/answers.ts:364` |
| [`PROVIDER_EVENT_KINDS`](#interface-PROVIDER_EVENT_KINDS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:605` |
| [`ROUND_TRIGGERS`](#interface-ROUND_TRIGGERS) | constant | ×0 | ×0 | What opened a task's round. | `packages/agent-factory/src/answers.ts:422` |
| [`TreeCount`](#interface-TreeCount) | type | ×0 | ×0 | `&lt;done>/&lt;total> tasks` or `&lt;done>/&lt;total> specifications`. | `packages/agent-factory/src/answers.ts:963` |
| [`TreeRowKind`](#interface-TreeRowKind) | type | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:958` |
| [`TreeRowType`](#interface-TreeRowType) | type | ×0 | ×0 | The type column: an agent's role, or the stage of a row that is no single agent. | `packages/agent-factory/src/answers.ts:960` |
| [`WorkKind`](#interface-WorkKind) | type | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:383` |
| [`WorkspaceConflict`](#interface-WorkspaceConflict) | interface | ×0 | ×0 |  | `packages/agent-factory/src/answers.ts:1043-1050` |

<a id="interface-WaveView"></a>

**`WaveView`** · `packages/agent-factory/src/answers.ts:212-265` · interface · ×19 files · ×62 uses

```ts
export interface WaveView extends Omit<WaveDeclaration, "overrides" | "way" | "after" | "base" | "contracts">
```

A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks.

<a id="interface-State"></a>

**`State`** · `packages/agent-factory/src/answers.ts:22` · type · ×18 files · ×42 uses

```ts
export type State
```

`waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
verdict comes as `/factory reviewed`.

<a id="interface-WaveStage"></a>

**`WaveStage`** · `packages/agent-factory/src/answers.ts:132` · type · ×18 files · ×40 uses

```ts
export type WaveStage
```

<a id="interface-AgentLaunch"></a>

**`AgentLaunch`** · `packages/agent-factory/src/answers.ts:36-42` · interface · ×14 files · ×25 uses

```ts
export interface AgentLaunch
```

One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed.

<a id="interface-Usage"></a>

**`Usage`** · `packages/agent-factory/src/answers.ts:106` · type · ×14 files · ×47 uses

```ts
export type Usage
```

Tokens and cost (dollars) of model calls; `input` is uncached input tokens.

<a id="interface-AgentType"></a>

**`AgentType`** · `packages/agent-factory/src/answers.ts:419` · type · ×12 files · ×29 uses

```ts
export type AgentType
```

<a id="interface-PlanState"></a>

**`PlanState`** · `packages/agent-factory/src/answers.ts:282-302` · interface · ×12 files · ×56 uses

```ts
export interface PlanState
```

<a id="interface-TaskRole"></a>

**`TaskRole`** · `packages/agent-factory/src/answers.ts:93` · type · ×12 files · ×18 uses

```ts
export type TaskRole
```

<a id="interface-WaveDeclaration"></a>

**`WaveDeclaration`** · `packages/agent-factory/src/answers.ts:152-182` · interface · ×11 files · ×26 uses

```ts
export interface WaveDeclaration
```

Line 1 of a wave's file. `base`: the commit the wave branched from; `origin`: the declaring Pi session's id. `after`:
the ids of the waves it waits for (absent: none); such a wave is declared `queued`, its branch cut at the target's
tip: its `start` event moves it to the target's tip or to a stack commit of the waves it is stacked on, its new `base`.
A wave without `after` starts at once on `base`, even while its `proof` runs: its tasks wait for the proof to pass.

<a id="interface-TASK_ROLES"></a>

**`TASK_ROLES`** · `packages/agent-factory/src/answers.ts:92` · constant · ×9 files · ×14 uses

```ts
export const TASK_ROLES
```

Which system prompt a task's agent starts with; absent: coder.

<a id="interface-Tier"></a>

**`Tier`** · `packages/agent-factory/src/answers.ts:96` · type · ×9 files · ×28 uses

```ts
export type Tier
```

<a id="interface-BrainstormLook"></a>

**`BrainstormLook`** · `packages/agent-factory/src/answers.ts:360` · type · ×8 files · ×17 uses

```ts
export type BrainstormLook
```

<a id="interface-Finding"></a>

**`Finding`** · `packages/agent-factory/src/answers.ts:43-50` · interface · ×8 files · ×21 uses

```ts
export interface Finding
```

<a id="interface-MachineUsage"></a>

**`MachineUsage`** · `packages/agent-factory/src/answers.ts:692-699` · type · ×8 files · ×24 uses

```ts
export type MachineUsage
```

Every figure is null when it could not be measured.

<a id="interface-AgentRow"></a>

**`AgentRow`** · `packages/agent-factory/src/answers.ts:896-912` · interface · ×7 files · ×31 uses

```ts
export interface AgentRow extends AgentRun
```

One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it.

<a id="interface-StoredSettings"></a>

**`StoredSettings`** · `packages/agent-factory/src/answers.ts:102` · type · ×7 files · ×15 uses

```ts
export type StoredSettings
```

Settings as stored or given: every key optional.

<a id="interface-Unknown"></a>

**`Unknown`** · `packages/agent-factory/src/answers.ts:890-894` · interface · ×7 files · ×13 uses

```ts
export interface Unknown
```

Data a derivation could not know; `why`: one line.

<a id="interface-WorkspaceView"></a>

**`WorkspaceView`** · `packages/agent-factory/src/answers.ts:1056-1106` · type · ×7 files · ×23 uses

```ts
export type WorkspaceView
```

The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`.

<a id="interface-ANSWER_VERSIONS"></a>

**`ANSWER_VERSIONS`** · `packages/agent-factory/src/answers.ts:11` · constant · ×6 files · ×10 uses

```ts
export const ANSWER_VERSIONS
```

The current version of each published answer; a break of `brainstorm.get` raises `waves.list` too, which nests it.

<a id="interface-AgentRun"></a>

**`AgentRun`** · `packages/agent-factory/src/answers.ts:554-575` · interface · ×6 files · ×19 uses

```ts
export interface AgentRun
```

One agent, wherever it ran (contract `metrics`).

<a id="interface-CommandFact"></a>

**`CommandFact`** · `packages/agent-factory/src/answers.ts:707-720` · type · ×6 files · ×14 uses

```ts
export type CommandFact
```

One measured command.

<a id="interface-DecisionAsk"></a>

**`DecisionAsk`** · `packages/agent-factory/src/answers.ts:128` · type · ×6 files · ×10 uses

```ts
export type DecisionAsk
```

The structured fields of an ask to the supervisor. `default`: the label of the option taken when nobody answers.

<a id="interface-Insights"></a>

**`Insights`** · `packages/agent-factory/src/answers.ts:850-888` · interface · ×6 files · ×11 uses

```ts
export interface Insights
```

The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave, `trend` only for all.

<a id="interface-MODEL_ROLES"></a>

**`MODEL_ROLES`** · `packages/agent-factory/src/answers.ts:97` · constant · ×6 files · ×6 uses

```ts
export const MODEL_ROLES
```

<a id="interface-AgentWay"></a>

**`AgentWay`** · `packages/agent-factory/src/answers.ts:143` · type · ×5 files · ×16 uses

```ts
export type AgentWay
```

How an agent runs: an assignment of a warm Pi in a pi-slot host, or a session of harness-bridge's engine.

<a id="interface-BrainstormRecordName"></a>

**`BrainstormRecordName`** · `packages/agent-factory/src/answers.ts:358` · type · ×5 files · ×17 uses

```ts
export type BrainstormRecordName
```

<a id="interface-PlanSpecification"></a>

**`PlanSpecification`** · `packages/agent-factory/src/answers.ts:334-345` · interface · ×5 files · ×13 uses

```ts
export interface PlanSpecification
```

One brainstorm specification of the plan, as stored on its record; ids `specification-<n>`.

<a id="interface-PlanView"></a>

**`PlanView`** · `packages/agent-factory/src/answers.ts:308-315` · interface · ×5 files · ×18 uses

```ts
export interface PlanView
```

A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.
`usage`: `runsUsage` of its agents, cost in dollars; null: none known.

<a id="interface-Settings"></a>

**`Settings`** · `packages/agent-factory/src/answers.ts:24-34` · interface · ×5 files · ×8 uses

```ts
export interface Settings
```

<a id="interface-Timeout"></a>

**`Timeout`** · `packages/agent-factory/src/answers.ts:108` · type · ×5 files · ×9 uses

```ts
export type Timeout
```

A limit a step ran into: what timed out, after how long.

<a id="interface-UiCheck"></a>

**`UiCheck`** · `packages/agent-factory/src/answers.ts:54-62` · interface · ×5 files · ×11 uses

```ts
export interface UiCheck
```

One check a reviewer ran (or could not run) in the task's running preview; it never rejects on its own.

<a id="interface-WaveDependency"></a>

**`WaveDependency`** · `packages/agent-factory/src/answers.ts:145` · interface · ×5 files · ×9 uses

```ts
export interface WaveDependency
```

A cross-repository dependency of a plan wave: the primary checkout of the other repository and the full sha it is provided at.

<a id="interface-WaveReason"></a>

**`WaveReason`** · `packages/agent-factory/src/answers.ts:133` · type · ×5 files · ×9 uses

```ts
export type WaveReason
```

<a id="interface-WaveTable"></a>

**`WaveTable`** · `packages/agent-factory/src/answers.ts:540-552` · interface · ×5 files · ×9 uses

```ts
export interface WaveTable
```

<a id="interface-WaveTableRow"></a>

**`WaveTableRow`** · `packages/agent-factory/src/answers.ts:503-523` · interface · ×5 files · ×14 uses

```ts
export interface WaveTableRow
```

One agent of a wave.

<a id="interface-BRAINSTORM_RECORDS"></a>

**`BRAINSTORM_RECORDS`** · `packages/agent-factory/src/answers.ts:357` · constant · ×4 files · ×10 uses

```ts
export const BRAINSTORM_RECORDS
```

<a id="interface-BrainstormAnswer"></a>

**`BrainstormAnswer`** · `packages/agent-factory/src/answers.ts:936` · type · ×4 files · ×5 uses

```ts
export type BrainstormAnswer
```

The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs, its relation graph and the work of its plans.

<a id="interface-FINAL_SCOUT_STATES"></a>

**`FINAL_SCOUT_STATES`** · `packages/agent-factory/src/answers.ts:122` · constant · ×4 files · ×7 uses

```ts
export const FINAL_SCOUT_STATES: readonly ScoutState[]
```

<a id="interface-MachineSample"></a>

**`MachineSample`** · `packages/agent-factory/src/answers.ts:722-732` · type · ×4 files · ×9 uses

```ts
export type MachineSample
```

The whole machine at one moment. `heavy`: the group of all measured commands; `agents`: everything else the factory runs.

<a id="interface-MergeData"></a>

**`MergeData`** · `packages/agent-factory/src/answers.ts:72-80` · interface · ×4 files · ×5 uses

```ts
export interface MergeData
```

<a id="interface-MinorFinding"></a>

**`MinorFinding`** · `packages/agent-factory/src/answers.ts:64-71` · interface · ×4 files · ×5 uses

```ts
export interface MinorFinding
```

A minor finding as stored (`TaskView.minors`, `WaveView.minors`): never starts a round, kept with its review's round.

<a id="interface-OrchestratorView"></a>

**`OrchestratorView`** · `packages/agent-factory/src/answers.ts:917-934` · interface · ×4 files · ×4 uses

```ts
export interface OrchestratorView
```

A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of
writing. `context`: the tokens its session holds now.

<a id="interface-PlanAnswer"></a>

**`PlanAnswer`** · `packages/agent-factory/src/answers.ts:353` · type · ×4 files · ×7 uses

```ts
export type PlanAnswer
```

The answer of `plans.get`. `standing`: where the whole plan stands over all its repositories, as its node in `BrainstormAnswer.work` says; `stage` is this store's alone.

<a id="interface-TIERS"></a>

**`TIERS`** · `packages/agent-factory/src/answers.ts:95` · constant · ×4 files · ×7 uses

```ts
export const TIERS
```

The model tiers a project names; `roles` say which role runs on which.

<a id="interface-TaskTime"></a>

**`TaskTime`** · `packages/agent-factory/src/answers.ts:808-825` · type · ×4 files · ×11 uses

```ts
export type TaskTime
```

Where a task's time went, ms, each null when its source recorded nothing; the parts need not sum to its duration.

<a id="interface-WavesListAnswer"></a>

**`WavesListAnswer`** · `packages/agent-factory/src/answers.ts:943` · type · ×4 files · ×5 uses

```ts
export type WavesListAnswer
```

The answer of `waves.list`.
- `brainstormRef`: the brainstorm of the session `origin`; null without a brainstorm session's `origin`
- `brainstorm`: what `brainstormRef` names, in full; null with it, and in a `brief` answer
- `workspaces`: the open workspaces of the listing's repository, every open one without a repository

<a id="interface-WorkspacesListAnswer"></a>

**`WorkspacesListAnswer`** · `packages/agent-factory/src/answers.ts:1108` · type · ×4 files · ×5 uses

```ts
export type WorkspacesListAnswer
```

The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s.

<a id="interface-AgentTable"></a>

**`AgentTable`** · `packages/agent-factory/src/answers.ts:1017-1025` · interface · ×3 files · ×5 uses

```ts
export interface AgentTable
```

<a id="interface-CONTEXT_PART_KINDS"></a>

**`CONTEXT_PART_KINDS`** · `packages/agent-factory/src/answers.ts:600` · constant · ×3 files · ×5 uses

```ts
export const CONTEXT_PART_KINDS
```

Every kind of part in an agent's first context.

<a id="interface-CoderTime"></a>

**`CoderTime`** · `packages/agent-factory/src/answers.ts:467-478` · interface · ×3 files · ×8 uses

```ts
export interface CoderTime
```

Where a coder's or documenter's time went by its session, kept with the wave because session files do not outlive it.

<a id="interface-CommandInsight"></a>

**`CommandInsight`** · `packages/agent-factory/src/answers.ts:737-754` · type · ×3 files · ×5 uses

```ts
export type CommandInsight
```

The runs of one command on one machine in the window. A sum is over the runs whose figure is known and null when none is; a peak is the highest known.

<a id="interface-CommandUse"></a>

**`CommandUse`** · `packages/agent-factory/src/answers.ts:703` · type · ×3 files · ×3 uses

```ts
export type CommandUse
```

What a heavy command is.

<a id="interface-ContextPartKind"></a>

**`ContextPartKind`** · `packages/agent-factory/src/answers.ts:601` · type · ×3 files · ×9 uses

```ts
export type ContextPartKind
```

<a id="interface-CoreBooking"></a>

**`CoreBooking`** · `packages/agent-factory/src/answers.ts:705` · type · ×3 files · ×4 uses

```ts
export type CoreBooking
```

The wait for cores before a command.

<a id="interface-FactoryTree"></a>

**`FactoryTree`** · `packages/agent-factory/src/answers.ts:1009-1016` · interface · ×3 files · ×3 uses

```ts
export interface FactoryTree
```

<a id="interface-FiveNumbers"></a>

**`FiveNumbers`** · `packages/agent-factory/src/answers.ts:579` · type · ×3 files · ×3 uses

```ts
export type FiveNumbers
```

Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default).

<a id="interface-GraphNode"></a>

**`GraphNode`** · `packages/agent-factory/src/answers.ts:381` · type · ×3 files · ×19 uses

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

**`InsightTask`** · `packages/agent-factory/src/answers.ts:581` · type · ×3 files · ×6 uses

```ts
export type InsightTask
```

A task of the scope that left `pending`. `cost`: its own runs and its scouts', its reviews not counted; `rounds`: 0 without a coder or documenter row.

<a id="interface-MachineInsight"></a>

**`MachineInsight`** · `packages/agent-factory/src/answers.ts:773-789` · type · ×3 files · ×5 uses

```ts
export type MachineInsight
```

<a id="interface-ModelRole"></a>

**`ModelRole`** · `packages/agent-factory/src/answers.ts:98` · type · ×3 files · ×6 uses

```ts
export type ModelRole
```

<a id="interface-NoteData"></a>

**`NoteData`** · `packages/agent-factory/src/answers.ts:82-88` · interface · ×3 files · ×6 uses

```ts
export interface NoteData
```

A coder's note (`factory_note`); `task`: the wave task a handover goes to.

<a id="interface-PointsSummary"></a>

**`PointsSummary`** · `packages/agent-factory/src/answers.ts:269-278` · interface · ×3 files · ×5 uses

```ts
export interface PointsSummary
```

The counts of a merged wave's points (`points` event, `WaveFold.points`).

<a id="interface-ProviderEventKind"></a>

**`ProviderEventKind`** · `packages/agent-factory/src/answers.ts:606` · type · ×3 files · ×5 uses

```ts
export type ProviderEventKind
```

<a id="interface-RoundTrigger"></a>

**`RoundTrigger`** · `packages/agent-factory/src/answers.ts:423` · type · ×3 files · ×6 uses

```ts
export type RoundTrigger
```

<a id="interface-SessionFigures"></a>

**`SessionFigures`** · `packages/agent-factory/src/answers.ts:432-453` · interface · ×3 files · ×9 uses

```ts
export interface SessionFigures
```

What an agent's session files give, summed over its sessions.

<a id="interface-SlotWait"></a>

**`SlotWait`** · `packages/agent-factory/src/answers.ts:124` · type · ×3 files · ×3 uses

```ts
export type SlotWait
```

What a runner waits for: cores of the machine's budget (`core-budget.ts`) or a pi-slot.

<a id="interface-SpecificationContracts"></a>

**`SpecificationContracts`** · `packages/agent-factory/src/answers.ts:303` · type · ×3 files · ×7 uses

```ts
export type SpecificationContracts
```

<a id="interface-Spread"></a>

**`Spread`** · `packages/agent-factory/src/answers.ts:735` · type · ×3 files · ×3 uses

```ts
export type Spread
```

Median and 95th percentile of the known values (linear interpolation, as `FiveNumbers`); null without one.

<a id="interface-THINKING_LEVELS"></a>

**`THINKING_LEVELS`** · `packages/agent-factory/src/answers.ts:140` · constant · ×3 files · ×3 uses

```ts
export const THINKING_LEVELS
```

The thinking levels of a wave's orchestrator, lowest first.

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `packages/agent-factory/src/answers.ts:141` · type · ×3 files · ×4 uses

```ts
export type ThinkingLevel
```

<a id="interface-TreeRow"></a>

**`TreeRow`** · `packages/agent-factory/src/answers.ts:967-1000` · interface · ×3 files · ×33 uses

```ts
export interface TreeRow
```

<a id="interface-UsageSum"></a>

**`UsageSum`** · `packages/agent-factory/src/answers.ts:756` · type · ×3 files · ×3 uses

```ts
export type UsageSum
```

`MachineUsage` of several launches or commands: CPU fields summed over the known, peaks the highest known, each null when none is known.

<a id="interface-WaveOverrides"></a>

**`WaveOverrides`** · `packages/agent-factory/src/answers.ts:138` · type · ×3 files · ×4 uses

```ts
export type WaveOverrides
```

The settings `waves.start` got, stored with the wave. Its tasks start with `models` and `maxRounds` from them,
`branch` = the wave's central branch. A declaration recorded with `squash` keeps the key; nothing reads it.

<a id="interface-WaveReview"></a>

**`WaveReview`** · `packages/agent-factory/src/answers.ts:183-197` · type · ×3 files · ×5 uses

```ts
export type WaveReview
```

<a id="interface-Window"></a>

**`Window`** · `packages/agent-factory/src/answers.ts:1028` · type · ×3 files · ×4 uses

```ts
export type Window
```

Which plans the per-task numbers span: `all` and `listed` every plan given (`listed`: a listing's window of `ms`), `plans` the newest `n`.

<a id="interface-WorkLink"></a>

**`WorkLink`** · `packages/agent-factory/src/answers.ts:394` · type · ×3 files · ×4 uses

```ts
export type WorkLink
```

`fulfilled`: the dependency no longer holds the node back. `reason`: the text stored with a plan's link; null without one and for waves and tasks.

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `packages/agent-factory/src/answers.ts:1054` · type · ×3 files · ×7 uses

```ts
export type WorkspaceState
```

<a id="interface-ArchitectView"></a>

**`ArchitectView`** · `packages/agent-factory/src/answers.ts:320-330` · interface · ×2 files · ×3 uses

```ts
export interface ArchitectView
```

The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file;
`time` (ms) null: an interrupted turn has none to end at.

<a id="interface-CoderFigures"></a>

**`CoderFigures`** · `packages/agent-factory/src/answers.ts:454-465` · interface · ×2 files · ×3 uses

```ts
export interface CoderFigures
```

<a id="interface-ErrorLog"></a>

**`ErrorLog`** · `packages/agent-factory/src/answers.ts:670-675` · type · ×2 files · ×3 uses

```ts
export type ErrorLog
```

Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider` them per provider ("unknown" for null).

<a id="interface-FEEDBACK_KINDS"></a>

**`FEEDBACK_KINDS`** · `packages/agent-factory/src/answers.ts:109` · constant · ×2 files · ×2 uses

```ts
export const FEEDBACK_KINDS
```

<a id="interface-FeedbackEntry"></a>

**`FeedbackEntry`** · `packages/agent-factory/src/answers.ts:111-120` · interface · ×2 files · ×4 uses

```ts
export interface FeedbackEntry
```

<a id="interface-FolderWaits"></a>

**`FolderWaits`** · `packages/agent-factory/src/answers.ts:666` · type · ×2 files · ×3 uses

```ts
export type FolderWaits
```

Per role with a `slot_wait` span in scope: how long its launches waited for their folder. `peakInUse` and `cap`: the
most reading folders in use when one of them got its folder, and the latest cap; null for a role that waits for a
pi-slot (coders).

<a id="interface-GateKind"></a>

**`GateKind`** · `packages/agent-factory/src/answers.ts:604` · type · ×2 files · ×3 uses

```ts
export type GateKind
```

<a id="interface-GraphSpan"></a>

**`GraphSpan`** · `packages/agent-factory/src/answers.ts:366` · type · ×2 files · ×3 uses

```ts
export type GraphSpan
```

ISO times; `end` null while it runs or does not rest, never earlier than `start`.

<a id="interface-InsightOutlier"></a>

**`InsightOutlier`** · `packages/agent-factory/src/answers.ts:583` · type · ×2 files · ×4 uses

```ts
export type InsightOutlier
```

An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `<type>:<id>` handle. Never on cost.

<a id="interface-InsightSummary"></a>

**`InsightSummary`** · `packages/agent-factory/src/answers.ts:833-848` · type · ×2 files · ×2 uses

```ts
export type InsightSummary
```

What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`.

<a id="interface-LaunchComposition"></a>

**`LaunchComposition`** · `packages/agent-factory/src/answers.ts:614` · type · ×2 files · ×2 uses

```ts
export type LaunchComposition
```

Launch contexts of a role: chars summed over `launches`, `share` of their sum.

<a id="interface-MapCoverage"></a>

**`MapCoverage`** · `packages/agent-factory/src/answers.ts:608` · type · ×2 files · ×3 uses

```ts
export type MapCoverage
```

File counts of a repository's map by state.

<a id="interface-OrchestrationOverhead"></a>

**`OrchestrationOverhead`** · `packages/agent-factory/src/answers.ts:645-648` · type · ×2 files · ×2 uses

```ts
export type OrchestrationOverhead
```

Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to its first task's start.

<a id="interface-ParallelismInsight"></a>

**`ParallelismInsight`** · `packages/agent-factory/src/answers.ts:652` · type · ×2 files · ×2 uses

```ts
export type ParallelismInsight
```

<a id="interface-PerTask"></a>

**`PerTask`** · `packages/agent-factory/src/answers.ts:1033-1041` · interface · ×2 files · ×1 uses

```ts
export interface PerTask
```

Per done task of the window's plans, each over the same tasks: `cost` and `time` the means of the tasks' own,
`allInCost` the plans' whole cost, `throughput` the plans' durations; null without a done task or with an unknown member.

<a id="interface-PressurePoint"></a>

**`PressurePoint`** · `packages/agent-factory/src/answers.ts:760-772` · type · ×2 files · ×5 uses

```ts
export type PressurePoint
```

One of at most 120 equal spans of the window; a span without a sample is left out. Shares are the span's means, 0..1.

<a id="interface-RUNTIME_PARTS"></a>

**`RUNTIME_PARTS`** · `packages/agent-factory/src/answers.ts:624` · constant · ×2 files · ×6 uses

```ts
export const RUNTIME_PARTS
```

A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`.

<a id="interface-RoleContext"></a>

**`RoleContext`** · `packages/agent-factory/src/answers.ts:616-621` · type · ×2 files · ×4 uses

```ts
export type RoleContext
```

Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no launch recorded in scope.

<a id="interface-RoleWaiting"></a>

**`RoleWaiting`** · `packages/agent-factory/src/answers.ts:660` · type · ×2 files · ×2 uses

```ts
export type RoleWaiting
```

waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first.

<a id="interface-RuntimeBreakdown"></a>

**`RuntimeBreakdown`** · `packages/agent-factory/src/answers.ts:628-634` · type · ×2 files · ×5 uses

```ts
export type RuntimeBreakdown
```

<a id="interface-RuntimeInsight"></a>

**`RuntimeInsight`** · `packages/agent-factory/src/answers.ts:636-639` · type · ×2 files · ×2 uses

```ts
export type RuntimeInsight
```

`breakdown` null: the wave predates the run facts; `total`: the covered waves' breakdowns summed, null: none covered.

<a id="interface-SettingsSource"></a>

**`SettingsSource`** · `packages/agent-factory/src/answers.ts:104` · type · ×2 files · ×2 uses

```ts
export type SettingsSource
```

Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch.

<a id="interface-Severity"></a>

**`Severity`** · `packages/agent-factory/src/answers.ts:23` · type · ×2 files · ×5 uses

```ts
export type Severity
```

<a id="interface-SpecificationOutcome"></a>

**`SpecificationOutcome`** · `packages/agent-factory/src/answers.ts:678-684` · type · ×2 files · ×4 uses

```ts
export type SpecificationOutcome
```

A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null while a wave runs.

<a id="interface-SpecificationState"></a>

**`SpecificationState`** · `packages/agent-factory/src/answers.ts:349` · type · ×2 files · ×3 uses

```ts
export type SpecificationState
```

`waves`: the tags of the plan's waves that name the specification, oldest first. `cost`: the sum of their known costs (dollars), null when none is known.

<a id="interface-SubjectUsage"></a>

**`SubjectUsage`** · `packages/agent-factory/src/answers.ts:758` · type · ×2 files · ×2 uses

```ts
export type SubjectUsage
```

What worked for one subject: its agents' launches and its measured commands.

<a id="interface-TaskRound"></a>

**`TaskRound`** · `packages/agent-factory/src/answers.ts:792-806` · type · ×2 files · ×5 uses

```ts
export type TaskRound
```

One round of a task; cost in dollars. Its times and cost come from `CoderTime`, null for a wave kept without it.

<a id="interface-ToolFailures"></a>

**`ToolFailures`** · `packages/agent-factory/src/answers.ts:655` · type · ×2 files · ×2 uses

```ts
export type ToolFailures
```

Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures.

<a id="interface-ToolInputShare"></a>

**`ToolInputShare`** · `packages/agent-factory/src/answers.ts:642` · type · ×2 files · ×2 uses

```ts
export type ToolInputShare
```

Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first.

<a id="interface-ToolProbes"></a>

**`ToolProbes`** · `packages/agent-factory/src/answers.ts:657` · type · ×2 files · ×2 uses

```ts
export type ToolProbes
```

Probes of a tool, from the tool-failure logs.

<a id="interface-UI_CHECK_RESULTS"></a>

**`UI_CHECK_RESULTS`** · `packages/agent-factory/src/answers.ts:51` · constant · ×2 files · ×3 uses

```ts
export const UI_CHECK_RESULTS
```

<a id="interface-UsageSubject"></a>

**`UsageSubject`** · `packages/agent-factory/src/answers.ts:701` · type · ×2 files · ×4 uses

```ts
export type UsageSubject
```

Whom a command or agent works for; every field null when unknown.

<a id="interface-WAVES_LIST_FULL_PARTS"></a>

**`WAVES_LIST_FULL_PARTS`** · `packages/agent-factory/src/answers.ts:953` · constant · ×2 files · ×2 uses

```ts
export const WAVES_LIST_FULL_PARTS
```

The parts of the full answer, which a call without `parts` gets.

<a id="interface-WaveGate"></a>

**`WaveGate`** · `packages/agent-factory/src/answers.ts:201` · type · ×2 files · ×4 uses

```ts
export type WaveGate
```

`flaky`: the failing test names (else the commands) of the steps that failed and then passed on their rerun; absent when none.

<a id="interface-WaveMerge"></a>

**`WaveMerge`** · `packages/agent-factory/src/answers.ts:206` · type · ×2 files · ×3 uses

```ts
export type WaveMerge
```

The commit range that reached the target: the wave's one commit, `to`, with `ref`, the ref that keeps its task
commits, and `commits`, how many. A wave recorded before every wave landed as one commit has neither.

<a id="interface-WaveState"></a>

**`WaveState`** · `packages/agent-factory/src/answers.ts:351` · type · ×2 files · ×2 uses

```ts
export type WaveState
```

<a id="interface-WaveTime"></a>

**`WaveTime`** · `packages/agent-factory/src/answers.ts:267` · type · ×2 files · ×2 uses

```ts
export type WaveTime
```

Wall time in ms. Parallel tasks sum, so the parts may exceed `total` (from its first `building` to its end or now).

<a id="interface-WaveUpdate"></a>

**`WaveUpdate`** · `packages/agent-factory/src/answers.ts:208` · type · ×2 files · ×2 uses

```ts
export type WaveUpdate
```

One `update` event as `waves.get` shows it: the task's `key` (null: the wave's own) and the fields it changed.

<a id="interface-WavesListPartsAnswer"></a>

**`WavesListPartsAnswer`** · `packages/agent-factory/src/answers.ts:957` · type · ×2 files · ×3 uses

```ts
export type WavesListPartsAnswer
```

The answer of `waves.list` with `parts`: `version` and the parts named, any other absent.

<a id="interface-WorkGraph"></a>

**`WorkGraph`** · `packages/agent-factory/src/answers.ts:415` · type · ×2 files · ×2 uses

```ts
export type WorkGraph
```

<a id="interface-WorkNode"></a>

**`WorkNode`** · `packages/agent-factory/src/answers.ts:397-414` · type · ×2 files · ×10 uses

```ts
export type WorkNode
```

<a id="interface-WorkspaceSync"></a>

**`WorkspaceSync`** · `packages/agent-factory/src/answers.ts:1110` · type · ×2 files · ×4 uses

```ts
export type WorkspaceSync
```

The answer of `workspaces.sync`; `reinstalled`: the package directories reinstalled.

<a id="interface-ArchitectTurnView"></a>

**`ArchitectTurnView`** · `packages/agent-factory/src/answers.ts:332` · type · ×1 files · ×1 uses

```ts
export type ArchitectTurnView
```

`specifications`: a done turn's contracts per specification, else empty.

<a id="interface-BrainstormGraph"></a>

**`BrainstormGraph`** · `packages/agent-factory/src/answers.ts:382` · type · ×1 files · ×2 uses

```ts
export type BrainstormGraph
```

<a id="interface-BrainstormItem"></a>

**`BrainstormItem`** · `packages/agent-factory/src/answers.ts:13` · type · ×1 files · ×3 uses

```ts
export type BrainstormItem
```

A brainstorm record's item as memory-store stores it: its record's fields beside these.

<a id="interface-BrainstormLog"></a>

**`BrainstormLog`** · `packages/agent-factory/src/answers.ts:359` · type · ×1 files · ×2 uses

```ts
export type BrainstormLog
```

<a id="interface-COMMIT_TITLE_RE"></a>

**`COMMIT_TITLE_RE`** · `packages/agent-factory/src/answers.ts:90` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_TITLE_RE
```

A conventional commit subject: the form the title of a task or wave must have.

<a id="interface-DecisionOption"></a>

**`DecisionOption`** · `packages/agent-factory/src/answers.ts:126` · type · ×1 files · ×1 uses

```ts
export type DecisionOption
```

One way to decide an ask; exactly one option of an ask is `recommended: true`.

<a id="interface-GateTime"></a>

**`GateTime`** · `packages/agent-factory/src/answers.ts:627` · type · ×1 files · ×2 uses

```ts
export type GateTime
```

Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those killed or on a broken environment.

<a id="interface-GraphCommit"></a>

**`GraphCommit`** · `packages/agent-factory/src/answers.ts:368` · type · ×1 files · ×1 uses

```ts
export type GraphCommit
```

A merged task's commit: git's short hash and its subject line.

<a id="interface-GraphNodeKind"></a>

**`GraphNodeKind`** · `packages/agent-factory/src/answers.ts:361` · type · ×1 files · ×1 uses

```ts
export type GraphNodeKind
```

<a id="interface-GraphStatus"></a>

**`GraphStatus`** · `packages/agent-factory/src/answers.ts:362` · type · ×1 files · ×2 uses

```ts
export type GraphStatus
```

<a id="interface-InputTokens"></a>

**`InputTokens`** · `packages/agent-factory/src/answers.ts:428` · type · ×1 files · ×1 uses

```ts
export type InputTokens
```

Input tokens by kind, as reported; `uncached` is `Usage.input`.

<a id="interface-InsightDay"></a>

**`InsightDay`** · `packages/agent-factory/src/answers.ts:831` · type · ×1 files · ×1 uses

```ts
export type InsightDay
```

The waves begun on one UTC day (`YYYY-MM-DD`). `tasks`: merged; `sentBackShare`: of the tasks with recorded rounds, those a check, a review, a conflict, a retry or the like sent back; a round a message opened does not count.

<a id="interface-InsightFinding"></a>

**`InsightFinding`** · `packages/agent-factory/src/answers.ts:829` · type · ×1 files · ×8 uses

```ts
export type InsightFinding
```

One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline; `note`: within the recent waves.

<a id="interface-InsightLane"></a>

**`InsightLane`** · `packages/agent-factory/src/answers.ts:686` · type · ×1 files · ×1 uses

```ts
export type InsightLane
```

One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown.

<a id="interface-MAP_VIEW_ROLES"></a>

**`MAP_VIEW_ROLES`** · `packages/agent-factory/src/answers.ts:1115` · constant · ×1 files · ×1 uses

```ts
export const MAP_VIEW_ROLES
```

`orchestrator` stands for the orchestrator and the architect, `coder` for every role launched on a task's paths.

<a id="interface-MapAgentView"></a>

**`MapAgentView`** · `packages/agent-factory/src/answers.ts:1122-1130` · interface · ×1 files · ×1 uses

```ts
export interface MapAgentView
```

`note` only when the map cannot be read: then `parts` is empty.

<a id="interface-MapPartKind"></a>

**`MapPartKind`** · `packages/agent-factory/src/answers.ts:1118` · type · ×1 files · ×1 uses

```ts
export type MapPartKind
```

`always`: in every launch context of the role; `on-demand`: in a launch whose goal or task names the directory.

<a id="interface-MapViewPart"></a>

**`MapViewPart`** · `packages/agent-factory/src/answers.ts:1120` · type · ×1 files · ×2 uses

```ts
export type MapViewPart
```

One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always part.

<a id="interface-MapViewRole"></a>

**`MapViewRole`** · `packages/agent-factory/src/answers.ts:1116` · type · ×1 files · ×1 uses

```ts
export type MapViewRole
```

<a id="interface-OrchestratorFigures"></a>

**`OrchestratorFigures`** · `packages/agent-factory/src/answers.ts:479-487` · interface · ×1 files · ×1 uses

```ts
export interface OrchestratorFigures
```

<a id="interface-OutputTokens"></a>

**`OutputTokens`** · `packages/agent-factory/src/answers.ts:426` · type · ×1 files · ×1 uses

```ts
export type OutputTokens
```

Output tokens by kind. `reasoning`: as the provider reported it (`usage.reasoning`, 0 when absent); `toolArguments`: estimated; `text`: the rest of `total`, never below 0.

<a id="interface-PLAN_MAP_KEYS"></a>

**`PLAN_MAP_KEYS`** · `packages/agent-factory/src/answers.ts:964` · constant · ×1 files · ×1 uses

```ts
export const PLAN_MAP_KEYS
```

<a id="interface-PlanMap"></a>

**`PlanMap`** · `packages/agent-factory/src/answers.ts:966` · type · ×1 files · ×3 uses

```ts
export type PlanMap
```

A plan's map numbers, summed over its stores' map reports.

<a id="interface-PlanStageFields"></a>

**`PlanStageFields`** · `packages/agent-factory/src/answers.ts:347` · type · ×1 files · ×2 uses

```ts
export type PlanStageFields
```

What a plan's answers carry of its state besides the waves.

<a id="interface-ReviewerFigures"></a>

**`ReviewerFigures`** · `packages/agent-factory/src/answers.ts:488-497` · interface · ×1 files · ×2 uses

```ts
export interface ReviewerFigures
```

<a id="interface-RoleInsight"></a>

**`RoleInsight`** · `packages/agent-factory/src/answers.ts:585-598` · interface · ×1 files · ×2 uses

```ts
export interface RoleInsight
```

One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a separate total.

<a id="interface-RoleSum"></a>

**`RoleSum`** · `packages/agent-factory/src/answers.ts:525-530` · interface · ×1 files · ×1 uses

```ts
export interface RoleSum
```

Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and `cost` as `sumKnown`.

<a id="interface-Roles"></a>

**`Roles`** · `packages/agent-factory/src/answers.ts:100` · type · ×1 files · ×1 uses

```ts
export type Roles
```

<a id="interface-RuntimePart"></a>

**`RuntimePart`** · `packages/agent-factory/src/answers.ts:625` · type · ×1 files · ×10 uses

```ts
export type RuntimePart
```

<a id="interface-ScoutFigures"></a>

**`ScoutFigures`** · `packages/agent-factory/src/answers.ts:498-501` · interface · ×1 files · ×1 uses

```ts
export interface ScoutFigures
```

<a id="interface-ScoutRow"></a>

**`ScoutRow`** · `packages/agent-factory/src/answers.ts:210` · type · ×1 files · ×1 uses

```ts
export type ScoutRow
```

A scout as a view row: `usage` its own calls (cost in dollars, unrounded; null: unknown), `context` the tokens its session holds now.

<a id="interface-ScoutState"></a>

**`ScoutState`** · `packages/agent-factory/src/answers.ts:121` · type · ×1 files · ×4 uses

```ts
export type ScoutState
```

<a id="interface-SummaryWave"></a>

**`SummaryWave`** · `packages/agent-factory/src/answers.ts:827` · type · ×1 files · ×2 uses

```ts
export type SummaryWave
```

A wave a finding or the costliest list names; `figure`: its own figure in words.

<a id="interface-TierModels"></a>

**`TierModels`** · `packages/agent-factory/src/answers.ts:99` · type · ×1 files · ×1 uses

```ts
export type TierModels
```

<a id="interface-TimeShare"></a>

**`TimeShare`** · `packages/agent-factory/src/answers.ts:611` · type · ×1 files · ×2 uses

```ts
export type TimeShare
```

ms and its share (0..1) of the whole it is part of; share null when that whole is 0.

<a id="interface-ToolUse"></a>

**`ToolUse`** · `packages/agent-factory/src/answers.ts:430` · type · ×1 files · ×2 uses

```ts
export type ToolUse
```

One tool's calls by one agent: `outTokens` their arguments written, `inTokens` their results read, both estimated.

<a id="interface-TreeHeader"></a>

**`TreeHeader`** · `packages/agent-factory/src/answers.ts:1001-1008` · interface · ×1 files · ×1 uses

```ts
export interface TreeHeader
```

<a id="interface-TreeMark"></a>

**`TreeMark`** · `packages/agent-factory/src/answers.ts:961` · type · ×1 files · ×8 uses

```ts
export type TreeMark
```

<a id="interface-TrendPoint"></a>

**`TrendPoint`** · `packages/agent-factory/src/answers.ts:688` · type · ×1 files · ×1 uses

```ts
export type TrendPoint
```

One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks.

<a id="interface-TypeTotal"></a>

**`TypeTotal`** · `packages/agent-factory/src/answers.ts:1026` · type · ×1 files · ×1 uses

```ts
export type TypeTotal
```

<a id="interface-UiCheckResult"></a>

**`UiCheckResult`** · `packages/agent-factory/src/answers.ts:52` · type · ×1 files · ×2 uses

```ts
export type UiCheckResult
```

<a id="interface-WAVES_LIST_SHORT_PARTS"></a>

**`WAVES_LIST_SHORT_PARTS`** · `packages/agent-factory/src/answers.ts:955` · constant · ×1 files · ×1 uses

```ts
export const WAVES_LIST_SHORT_PARTS
```

The parts a call gets only by name.

<a id="interface-WaveFlow"></a>

**`WaveFlow`** · `packages/agent-factory/src/answers.ts:532-539` · interface · ×1 files · ×4 uses

```ts
export interface WaveFlow
```

How the wave's time flowed between its tasks and agents.

<a id="interface-WaveListRow"></a>

**`WaveListRow`** · `packages/agent-factory/src/answers.ts:945` · type · ×1 files · ×1 uses

```ts
export type WaveListRow
```

A wave as one line of a listing: the fields of its `WaveView` that need no text of its work.

<a id="interface-WaveParallelism"></a>

**`WaveParallelism`** · `packages/agent-factory/src/answers.ts:651` · type · ×1 files · ×1 uses

```ts
export type WaveParallelism
```

Sum of a wave's rows' known wallMs over its wall time; `coders*` from the table's flow.

<a id="interface-WaveTaskState"></a>

**`WaveTaskState`** · `packages/agent-factory/src/answers.ts:350` · type · ×1 files · ×1 uses

```ts
export type WaveTaskState
```

<a id="interface-WavesListPart"></a>

**`WavesListPart`** · `packages/agent-factory/src/answers.ts:951` · type · ×1 files · ×2 uses

```ts
export type WavesListPart
```

<a id="interface-WavesListParts"></a>

**`WavesListParts`** · `packages/agent-factory/src/answers.ts:950` · type · ×1 files · ×2 uses

```ts
export type WavesListParts
```

Every part a `waves.list` call can name in `parts`: those of the full answer and three short ones.
- `waveRows`: `waves` as rows; `activeAgents`: the active ones of `agents.rows`; `cost`: `tree.header.cost`

<a id="interface-WorkAction"></a>

**`WorkAction`** · `packages/agent-factory/src/answers.ts:396` · type · ×1 files · ×1 uses

```ts
export type WorkAction
```

What the owner may do to the node now through `brainstorm.call` (contract plan-links).

<a id="interface-WorkState"></a>

**`WorkState`** · `packages/agent-factory/src/answers.ts:392` · type · ×1 files · ×2 uses

```ts
export type WorkState
```

draft: a plan the owner has not approved. parked: such a plan set aside by the owner.
waiting: starts by itself once every `after` link is fulfilled, or once what `waitingFor` names is there.
ready: nothing left to wait for, not started yet (short-lived). running: started, not final.
done: a landed plan, a merged wave, a merged task. cancelled: final without result.
stuck: does not go on by itself (a failed landing, a refused start, a blocked wave, a blocked task, or waiting
behind a dependency that is cancelled or stuck).

<a id="interface-ErrorRow"></a>

**`ErrorRow`** · `packages/agent-factory/src/answers.ts:668` · type · ×0 files · ×0 uses

```ts
export type ErrorRow
```

<a id="interface-FeedbackKind"></a>

**`FeedbackKind`** · `packages/agent-factory/src/answers.ts:110` · type · ×0 files · ×0 uses

```ts
export type FeedbackKind
```

<a id="interface-GATE_KINDS"></a>

**`GATE_KINDS`** · `packages/agent-factory/src/answers.ts:603` · constant · ×0 files · ×0 uses

```ts
export const GATE_KINDS
```

`merge_batch`: one run for several merges of the queue, recorded for the merge that ran it.

<a id="interface-GraphAgent"></a>

**`GraphAgent`** · `packages/agent-factory/src/answers.ts:370` · type · ×0 files · ×0 uses

```ts
export type GraphAgent
```

An agent node's launch (null while none is recorded), first-request cache share and its `contexts.get` handle.

<a id="interface-GraphTokens"></a>

**`GraphTokens`** · `packages/agent-factory/src/answers.ts:364` · type · ×0 files · ×0 uses

```ts
export type GraphTokens
```

`input` the uncached input: the four never overlap.

<a id="interface-PROVIDER_EVENT_KINDS"></a>

**`PROVIDER_EVENT_KINDS`** · `packages/agent-factory/src/answers.ts:605` · constant · ×0 files · ×0 uses

```ts
export const PROVIDER_EVENT_KINDS
```

<a id="interface-ROUND_TRIGGERS"></a>

**`ROUND_TRIGGERS`** · `packages/agent-factory/src/answers.ts:422` · constant · ×0 files · ×0 uses

```ts
export const ROUND_TRIGGERS
```

What opened a task's round.

<a id="interface-TreeCount"></a>

**`TreeCount`** · `packages/agent-factory/src/answers.ts:963` · type · ×0 files · ×0 uses

```ts
export type TreeCount
```

`<done>/<total> tasks` or `<done>/<total> specifications`.

<a id="interface-TreeRowKind"></a>

**`TreeRowKind`** · `packages/agent-factory/src/answers.ts:958` · type · ×0 files · ×0 uses

```ts
export type TreeRowKind
```

<a id="interface-TreeRowType"></a>

**`TreeRowType`** · `packages/agent-factory/src/answers.ts:960` · type · ×0 files · ×0 uses

```ts
export type TreeRowType
```

The type column: an agent's role, or the stage of a row that is no single agent.

<a id="interface-WorkKind"></a>

**`WorkKind`** · `packages/agent-factory/src/answers.ts:383` · type · ×0 files · ×0 uses

```ts
export type WorkKind
```

<a id="interface-WorkspaceConflict"></a>

**`WorkspaceConflict`** · `packages/agent-factory/src/answers.ts:1043-1050` · interface · ×0 files · ×0 uses

```ts
export interface WorkspaceConflict
```
