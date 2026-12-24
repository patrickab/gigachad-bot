# `src/frontend/lib/factory-answers/answers.ts`

Generated copy of the agent factory's answer types: the shape of all factory data the frontend reads.

The agent factory (runs coding agents in the background, checks and merges their work) publishes the shapes of its read answers in one dependency-free file. This copy lets the frontend type waves (groups of tasks merged together), plans, brainstorms, insights, workspaces and map views without depending on the factory package. Its comments are the reference for what each field means and when it is null.

Consumes:
- The agent-factory package's src/answers.ts at the commit named in line 1, copied by scripts/sync-factory-answers.sh

Provides:
- Types of the answers of waves.list, brainstorm.get, plans.get, insights, workspaces.get, workspaces.list, workspaces.sync and map.agentView
- The current version number of each versioned answer, for a client to compare with the version an answer carries
- The closed value lists (model tiers, roles, gate kinds, runtime parts and the like) as runtime constants beside their types

Invariants:
- Never edited by hand: change agent-factory's src/answers.ts and rerun scripts/sync-factory-answers.sh
- Imports nothing, so a client type-checks it without Bun, node or Pi types
- A removed or retyped key path raises that answer's version; a break of brainstorm.get raises waves.list too, which nests it
- null means unknown, never zero, in the insights figures; costs are unrounded dollars and durations milliseconds

Facts:
- An answer without a version counts as version 1
- The workspaces.get answer carries no version field although it is listed as versioned; workspaces.list carries the version of workspaces.get
- The map.agentView answer has no version entry
- A wave's stage is the one stored stage, while stages lists every stage active now
- A wave can need the supervisor while running is true: read attention, not running
- The time parts of a wave can exceed its total because parallel tasks sum; the runtime parts in insights partition the wall time exactly
- A tree row's context is the output tokens of all the agent's calls, while an agent row's context is the tokens its session holds now
- A tree row's id is the same at every read and starts with its group, so open state can be keyed on it

## Directory

- [`src/frontend/lib/factory-answers/`](../factory-answers.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](../../features/factory/AgentWindow.tsx.md)
- [`src/frontend/features/pi/AgentLine.tsx`](../../features/pi/AgentLine.tsx.md)
- [`src/frontend/features/pi/FactoryDocs.tsx`](../../features/pi/FactoryDocs.tsx.md)
- [`src/frontend/features/pi/InsightBlockers.tsx`](../../features/pi/InsightBlockers.tsx.md)
- [`src/frontend/features/pi/InsightContext.tsx`](../../features/pi/InsightContext.tsx.md)
- [`src/frontend/features/pi/InsightRuntime.tsx`](../../features/pi/InsightRuntime.tsx.md)
- [`src/frontend/features/pi/InsightSpecifications.tsx`](../../features/pi/InsightSpecifications.tsx.md)
- [`src/frontend/features/pi/InsightSwimlanes.tsx`](../../features/pi/InsightSwimlanes.tsx.md)
- [`src/frontend/features/pi/PlanTree.tsx`](../../features/pi/PlanTree.tsx.md)
- [`src/frontend/features/pi/WaveAnalytics.tsx`](../../features/pi/WaveAnalytics.tsx.md)
- [`src/frontend/features/pi/brainstormOverview.ts`](../../features/pi/brainstormOverview.ts.md)
- [`src/frontend/features/pi/mapAgentView.ts`](../../features/pi/mapAgentView.ts.md)
- [`src/frontend/features/pi/planTree.ts`](../../features/pi/planTree.ts.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](../../features/pi/useBrainstorm.ts.md)
- [`src/frontend/features/pi/waveAnalytics.ts`](../../features/pi/waveAnalytics.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answer-samples.ts`](answer-samples.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentType`](#interface-AgentType) | type | ×9 | ×19 |  | `src/frontend/lib/factory-answers/answers.ts:377` |
| [`Tier`](#interface-Tier) | type | ×4 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:95` |
| [`AgentRow`](#interface-AgentRow) | interface | ×3 | ×6 | One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it. | `src/frontend/lib/factory-answers/answers.ts:665-681` |
| [`BrainstormAnswer`](#interface-BrainstormAnswer) | type | ×3 | ×5 | The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs and its relation graph. | `src/frontend/lib/factory-answers/answers.ts:705` |
| [`BrainstormRecordName`](#interface-BrainstormRecordName) | type | ×3 | ×15 |  | `src/frontend/lib/factory-answers/answers.ts:349` |
| [`Insights`](#interface-Insights) | interface | ×3 | ×7 | The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave,… | `src/frontend/lib/factory-answers/answers.ts:626-657` |
| [`MapAgentView`](#interface-MapAgentView) | interface | ×3 | ×5 | `note` only when the map cannot be read: then `parts` is empty. | `src/frontend/lib/factory-answers/answers.ts:848-856` |
| [`AgentLaunch`](#interface-AgentLaunch) | interface | ×2 | ×2 | One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed. | `src/frontend/lib/factory-answers/answers.ts:37-43` |
| [`BrainstormItem`](#interface-BrainstormItem) | type | ×2 | ×2 | A brainstorm record's item as memory-store stores it: its record's fields beside these. | `src/frontend/lib/factory-answers/answers.ts:14` |
| [`CONTEXT_PART_KINDS`](#interface-CONTEXT_PART_KINDS) | constant | ×2 | ×3 | Every kind of part in an agent's first context. | `src/frontend/lib/factory-answers/answers.ts:543` |
| [`FiveNumbers`](#interface-FiveNumbers) | type | ×2 | ×2 | Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default). | `src/frontend/lib/factory-answers/answers.ts:522` |
| [`GraphCommit`](#interface-GraphCommit) | type | ×2 | ×3 | A merged task's commit: git's short hash and its subject line. | `src/frontend/lib/factory-answers/answers.ts:359` |
| [`MapViewPart`](#interface-MapViewPart) | type | ×2 | ×5 | One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always… | `src/frontend/lib/factory-answers/answers.ts:846` |
| [`MapViewRole`](#interface-MapViewRole) | type | ×2 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:842` |
| [`OrchestratorView`](#interface-OrchestratorView) | interface | ×2 | ×2 | A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of… | `src/frontend/lib/factory-answers/answers.ts:686-703` |
| [`PlanAnswer`](#interface-PlanAnswer) | type | ×2 | ×3 | The answer of `plans.get`. | `src/frontend/lib/factory-answers/answers.ts:344` |
| [`RUNTIME_PARTS`](#interface-RUNTIME_PARTS) | constant | ×2 | ×2 | A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`. | `src/frontend/lib/factory-answers/answers.ts:566` |
| [`RoleContext`](#interface-RoleContext) | type | ×2 | ×4 | Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no… | `src/frontend/lib/factory-answers/answers.ts:558-563` |
| [`RoleInsight`](#interface-RoleInsight) | interface | ×2 | ×3 | One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a… | `src/frontend/lib/factory-answers/answers.ts:528-541` |
| [`RoleSum`](#interface-RoleSum) | interface | ×2 | ×3 | Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and… | `src/frontend/lib/factory-answers/answers.ts:468-473` |
| [`RuntimeBreakdown`](#interface-RuntimeBreakdown) | type | ×2 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:570-576` |
| [`SpecificationOutcome`](#interface-SpecificationOutcome) | type | ×2 | ×8 | A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null… | `src/frontend/lib/factory-answers/answers.ts:614-620` |
| [`TIERS`](#interface-TIERS) | constant | ×2 | ×2 | The model tiers a project names; `roles` say which role runs on which. | `src/frontend/lib/factory-answers/answers.ts:94` |
| [`Usage`](#interface-Usage) | type | ×2 | ×2 | Tokens and cost (dollars) of model calls; `input` is uncached input tokens. | `src/frontend/lib/factory-answers/answers.ts:105` |
| [`WaveView`](#interface-WaveView) | interface | ×2 | ×3 | A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks. | `src/frontend/lib/factory-answers/answers.ts:207-260` |
| [`WavesListAnswer`](#interface-WavesListAnswer) | type | ×2 | ×2 | The answer of `waves.list`. | `src/frontend/lib/factory-answers/answers.ts:712` |
| [`ArchitectView`](#interface-ArchitectView) | interface | ×1 | ×1 | The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file; `time`… | `src/frontend/lib/factory-answers/answers.ts:311-321` |
| [`BrainstormGraph`](#interface-BrainstormGraph) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:373` |
| [`BrainstormLog`](#interface-BrainstormLog) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:350` |
| [`ContextPartKind`](#interface-ContextPartKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:544` |
| [`ErrorLog`](#interface-ErrorLog) | type | ×1 | ×3 | Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider`… | `src/frontend/lib/factory-answers/answers.ts:606-611` |
| [`FactoryTree`](#interface-FactoryTree) | interface | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:764-771` |
| [`GATE_KINDS`](#interface-GATE_KINDS) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:545` |
| [`GateKind`](#interface-GateKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:546` |
| [`GateTime`](#interface-GateTime) | type | ×1 | ×1 | Summed over gate facts; parallel gates overlap, so not part of the partition. | `src/frontend/lib/factory-answers/answers.ts:569` |
| [`GraphNode`](#interface-GraphNode) | type | ×1 | ×1 | `state`: a wave's stage, a task's state, an agent's status; null for a brainstorm record. `cost` (dollars, unrounded)… | `src/frontend/lib/factory-answers/answers.ts:372` |
| [`GraphNodeKind`](#interface-GraphNodeKind) | type | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:352` |
| [`GraphSpan`](#interface-GraphSpan) | type | ×1 | ×2 | ISO times; `end` null while it runs or does not rest, never earlier than `start`. | `src/frontend/lib/factory-answers/answers.ts:357` |
| [`GraphStatus`](#interface-GraphStatus) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:353` |
| [`GraphTokens`](#interface-GraphTokens) | type | ×1 | ×2 | `input` the uncached input: the four never overlap. | `src/frontend/lib/factory-answers/answers.ts:355` |
| [`InsightLane`](#interface-InsightLane) | type | ×1 | ×6 | One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown. | `src/frontend/lib/factory-answers/answers.ts:622` |
| [`InsightOutlier`](#interface-InsightOutlier) | type | ×1 | ×4 | An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `&lt;type>:&lt;id>`… | `src/frontend/lib/factory-answers/answers.ts:526` |
| [`MODEL_ROLES`](#interface-MODEL_ROLES) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:96` |
| [`OrchestrationOverhead`](#interface-OrchestrationOverhead) | type | ×1 | ×2 | Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to… | `src/frontend/lib/factory-answers/answers.ts:587-590` |
| [`PROVIDER_EVENT_KINDS`](#interface-PROVIDER_EVENT_KINDS) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:547` |
| [`ParallelismInsight`](#interface-ParallelismInsight) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:594` |
| [`PlanView`](#interface-PlanView) | interface | ×1 | ×1 | A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.… | `src/frontend/lib/factory-answers/answers.ts:299-306` |
| [`ProviderEventKind`](#interface-ProviderEventKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:548` |
| [`RoleWaiting`](#interface-RoleWaiting) | type | ×1 | ×3 | waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first. | `src/frontend/lib/factory-answers/answers.ts:602` |
| [`Roles`](#interface-Roles) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:99` |
| [`SessionFigures`](#interface-SessionFigures) | interface | ×1 | ×1 | What an agent's session files give, summed over its sessions. | `src/frontend/lib/factory-answers/answers.ts:390-411` |
| [`State`](#interface-State) | type | ×1 | ×1 | `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a task… | `src/frontend/lib/factory-answers/answers.ts:23` |
| [`TASK_ROLES`](#interface-TASK_ROLES) | constant | ×1 | ×1 | Which system prompt a task's agent starts with; absent: coder. | `src/frontend/lib/factory-answers/answers.ts:91` |
| [`TaskRole`](#interface-TaskRole) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:92` |
| [`ToolFailures`](#interface-ToolFailures) | type | ×1 | ×2 | Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures. | `src/frontend/lib/factory-answers/answers.ts:597` |
| [`ToolInputShare`](#interface-ToolInputShare) | type | ×1 | ×2 | Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first. | `src/frontend/lib/factory-answers/answers.ts:584` |
| [`TreeRow`](#interface-TreeRow) | interface | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:722-755` |
| [`TrendPoint`](#interface-TrendPoint) | type | ×1 | ×2 | One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks. | `src/frontend/lib/factory-answers/answers.ts:624` |
| [`TypeTotal`](#interface-TypeTotal) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:781` |
| [`Unknown`](#interface-Unknown) | interface | ×1 | ×1 | Data a derivation could not know; `why`: one line. | `src/frontend/lib/factory-answers/answers.ts:659-663` |
| [`WaveReview`](#interface-WaveReview) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:180-192` |
| [`WaveStage`](#interface-WaveStage) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:133` |
| [`WaveState`](#interface-WaveState) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:342` |
| [`WaveTable`](#interface-WaveTable) | interface | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:483-495` |
| [`WaveTableRow`](#interface-WaveTableRow) | interface | ×1 | ×5 | One agent of a wave. | `src/frontend/lib/factory-answers/answers.ts:446-466` |
| [`WorkspaceView`](#interface-WorkspaceView) | type | ×1 | ×1 | The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`. | `src/frontend/lib/factory-answers/answers.ts:802-832` |
| [`WorkspacesListAnswer`](#interface-WorkspacesListAnswer) | type | ×1 | ×1 | The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s. | `src/frontend/lib/factory-answers/answers.ts:834` |
| [`ANSWER_VERSIONS`](#interface-ANSWER_VERSIONS) | constant | ×0 | ×0 | The current version of each published answer; a break of `brainstorm.get` raises `waves.list` too, which nests it. | `src/frontend/lib/factory-answers/answers.ts:12` |
| [`AgentRun`](#interface-AgentRun) | interface | ×0 | ×0 | One agent, wherever it ran (contract `metrics`). | `src/frontend/lib/factory-answers/answers.ts:497-518` |
| [`AgentTable`](#interface-AgentTable) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:772-780` |
| [`ArchitectTurnView`](#interface-ArchitectTurnView) | type | ×0 | ×0 | `specifications`: a done turn's contracts per specification, else empty. | `src/frontend/lib/factory-answers/answers.ts:323` |
| [`BRAINSTORM_RECORDS`](#interface-BRAINSTORM_RECORDS) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:348` |
| [`BrainstormLook`](#interface-BrainstormLook) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:351` |
| [`CoderFigures`](#interface-CoderFigures) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:412-421` |
| [`DecisionAsk`](#interface-DecisionAsk) | type | ×0 | ×0 | The structured fields of an ask to the supervisor. `default`: the label of the option taken when nobody answers. | `src/frontend/lib/factory-answers/answers.ts:129` |
| [`DecisionOption`](#interface-DecisionOption) | type | ×0 | ×0 | One way to decide an ask; exactly one option of an ask is `recommended: true`. | `src/frontend/lib/factory-answers/answers.ts:127` |
| [`ErrorRow`](#interface-ErrorRow) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:604` |
| [`FEEDBACK_KINDS`](#interface-FEEDBACK_KINDS) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:108` |
| [`FINAL_SCOUT_STATES`](#interface-FINAL_SCOUT_STATES) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:121` |
| [`FeedbackEntry`](#interface-FeedbackEntry) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:110-119` |
| [`FeedbackKind`](#interface-FeedbackKind) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:109` |
| [`Finding`](#interface-Finding) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:44-51` |
| [`GraphAgent`](#interface-GraphAgent) | type | ×0 | ×0 | An agent node's launch (null while none is recorded), first-request cache share and its `contexts.get` handle. | `src/frontend/lib/factory-answers/answers.ts:361` |
| [`InputTokens`](#interface-InputTokens) | type | ×0 | ×0 | Input tokens by kind, as reported; `uncached` is `Usage.input`. | `src/frontend/lib/factory-answers/answers.ts:386` |
| [`InsightTask`](#interface-InsightTask) | type | ×0 | ×0 | A task of the scope that left `pending`. `cost`: its own runs and its scouts', its reviews not counted; `rounds`: 0… | `src/frontend/lib/factory-answers/answers.ts:524` |
| [`LaunchComposition`](#interface-LaunchComposition) | type | ×0 | ×0 | Launch contexts of a role: chars summed over `launches`, `share` of their sum. | `src/frontend/lib/factory-answers/answers.ts:556` |
| [`MAP_VIEW_ROLES`](#interface-MAP_VIEW_ROLES) | constant | ×0 | ×0 | `orchestrator` stands for the orchestrator and the architect, `coder` for every role launched on a task's paths. | `src/frontend/lib/factory-answers/answers.ts:841` |
| [`MapCoverage`](#interface-MapCoverage) | type | ×0 | ×0 | File counts of a repository's map by state. | `src/frontend/lib/factory-answers/answers.ts:550` |
| [`MapPartKind`](#interface-MapPartKind) | type | ×0 | ×0 | `always`: in every launch context of the role; `on-demand`: in a launch whose goal or task names the directory. | `src/frontend/lib/factory-answers/answers.ts:844` |
| [`MergeData`](#interface-MergeData) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:73-81` |
| [`MinorFinding`](#interface-MinorFinding) | interface | ×0 | ×0 | A minor finding as stored (`TaskView.minors`, `WaveView.minors`): never starts a round, kept with its review's round. | `src/frontend/lib/factory-answers/answers.ts:65-72` |
| [`ModelRole`](#interface-ModelRole) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:97` |
| [`NoteData`](#interface-NoteData) | interface | ×0 | ×0 | A coder's note (`factory_note`); `task`: the wave task a handover goes to. | `src/frontend/lib/factory-answers/answers.ts:83-89` |
| [`OrchestratorFigures`](#interface-OrchestratorFigures) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:422-430` |
| [`OutputTokens`](#interface-OutputTokens) | type | ×0 | ×0 | Output tokens by kind. `reasoning`: as the provider reported it (`usage.reasoning`, 0 when absent); `toolArguments`:… | `src/frontend/lib/factory-answers/answers.ts:384` |
| [`PLAN_MAP_KEYS`](#interface-PLAN_MAP_KEYS) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:719` |
| [`PerTask`](#interface-PerTask) | interface | ×0 | ×0 | Per done task of the window's plans, each over the same tasks: `cost` and `time` the means of the tasks' own,… | `src/frontend/lib/factory-answers/answers.ts:788-796` |
| [`PlanMap`](#interface-PlanMap) | type | ×0 | ×0 | A plan's map numbers, summed over its stores' map reports. | `src/frontend/lib/factory-answers/answers.ts:721` |
| [`PlanSpecification`](#interface-PlanSpecification) | interface | ×0 | ×0 | One brainstorm specification of the plan, as stored on its record; ids `specification-&lt;n>`. | `src/frontend/lib/factory-answers/answers.ts:325-336` |
| [`PlanStageFields`](#interface-PlanStageFields) | type | ×0 | ×0 | What a plan's answers carry of its state besides the waves. | `src/frontend/lib/factory-answers/answers.ts:338` |
| [`PlanState`](#interface-PlanState) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:277-293` |
| [`PointsSummary`](#interface-PointsSummary) | interface | ×0 | ×0 | The counts of a merged wave's points (`points` event, `WaveFold.points`). | `src/frontend/lib/factory-answers/answers.ts:264-273` |
| [`ROUND_TRIGGERS`](#interface-ROUND_TRIGGERS) | constant | ×0 | ×0 | What opened a task's round. | `src/frontend/lib/factory-answers/answers.ts:380` |
| [`ReviewerFigures`](#interface-ReviewerFigures) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:431-440` |
| [`RoundTrigger`](#interface-RoundTrigger) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:381` |
| [`RuntimeInsight`](#interface-RuntimeInsight) | type | ×0 | ×0 | `breakdown` null: the wave predates the run facts; `total`: the covered waves' breakdowns summed, null: none covered. | `src/frontend/lib/factory-answers/answers.ts:578-581` |
| [`RuntimePart`](#interface-RuntimePart) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:567` |
| [`SLOT_NAMES`](#interface-SLOT_NAMES) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:122` |
| [`ScoutFigures`](#interface-ScoutFigures) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:441-444` |
| [`ScoutRow`](#interface-ScoutRow) | type | ×0 | ×0 | A scout as a view row: `usage` its own calls (cost in dollars, unrounded; null: unknown), `context` the tokens its… | `src/frontend/lib/factory-answers/answers.ts:205` |
| [`ScoutState`](#interface-ScoutState) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:120` |
| [`Settings`](#interface-Settings) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:25-35` |
| [`SettingsSource`](#interface-SettingsSource) | type | ×0 | ×0 | Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch. | `src/frontend/lib/factory-answers/answers.ts:103` |
| [`Severity`](#interface-Severity) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:24` |
| [`SlotName`](#interface-SlotName) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:123` |
| [`SlotWait`](#interface-SlotWait) | type | ×0 | ×0 | What a runner waits for: a test-slots queue or a pi-slot. | `src/frontend/lib/factory-answers/answers.ts:125` |
| [`SpecificationContracts`](#interface-SpecificationContracts) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:294` |
| [`SpecificationState`](#interface-SpecificationState) | type | ×0 | ×0 | `waves`: the tags of the plan's waves that name the specification, oldest first. `cost`: the sum of their known costs… | `src/frontend/lib/factory-answers/answers.ts:340` |
| [`StoredSettings`](#interface-StoredSettings) | type | ×0 | ×0 | Settings as stored or given: every key optional. | `src/frontend/lib/factory-answers/answers.ts:101` |
| [`THINKING_LEVELS`](#interface-THINKING_LEVELS) | constant | ×0 | ×0 | The thinking levels of a wave's orchestrator, lowest first. | `src/frontend/lib/factory-answers/answers.ts:141` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:142` |
| [`TierModels`](#interface-TierModels) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:98` |
| [`TimeShare`](#interface-TimeShare) | type | ×0 | ×0 | ms and its share (0..1) of the whole it is part of; share null when that whole is 0. | `src/frontend/lib/factory-answers/answers.ts:553` |
| [`Timeout`](#interface-Timeout) | type | ×0 | ×0 | A limit a step ran into: what timed out, after how long. | `src/frontend/lib/factory-answers/answers.ts:107` |
| [`ToolProbes`](#interface-ToolProbes) | type | ×0 | ×0 | Probes of a tool, from the tool-failure logs. | `src/frontend/lib/factory-answers/answers.ts:599` |
| [`ToolUse`](#interface-ToolUse) | type | ×0 | ×0 | One tool's calls by one agent: `outTokens` their arguments written, `inTokens` their results read, both estimated. | `src/frontend/lib/factory-answers/answers.ts:388` |
| [`TreeCount`](#interface-TreeCount) | type | ×0 | ×0 | `&lt;done>/&lt;total> tasks` or `&lt;done>/&lt;total> specifications`. | `src/frontend/lib/factory-answers/answers.ts:718` |
| [`TreeHeader`](#interface-TreeHeader) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:756-763` |
| [`TreeMark`](#interface-TreeMark) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:716` |
| [`TreeRowKind`](#interface-TreeRowKind) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:713` |
| [`TreeRowType`](#interface-TreeRowType) | type | ×0 | ×0 | The type column: an agent's role, or the stage of a row that is no single agent. | `src/frontend/lib/factory-answers/answers.ts:715` |
| [`UI_CHECK_RESULTS`](#interface-UI_CHECK_RESULTS) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:52` |
| [`UiCheck`](#interface-UiCheck) | interface | ×0 | ×0 | One check a reviewer ran (or could not run) in the task's running preview; it never rejects on its own. | `src/frontend/lib/factory-answers/answers.ts:55-63` |
| [`UiCheckResult`](#interface-UiCheckResult) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:53` |
| [`WaveDeclaration`](#interface-WaveDeclaration) | interface | ×0 | ×0 | Line 1 of a wave's file. `base`: the commit the wave branched from; `origin`: the declaring Pi session's id. `after`:… | `src/frontend/lib/factory-answers/answers.ts:151-179` |
| [`WaveDependency`](#interface-WaveDependency) | interface | ×0 | ×0 | A cross-repository dependency of a plan wave: the primary checkout of the other repository and the full sha it is… | `src/frontend/lib/factory-answers/answers.ts:144` |
| [`WaveFlow`](#interface-WaveFlow) | interface | ×0 | ×0 | How the wave's time flowed between its tasks and agents. | `src/frontend/lib/factory-answers/answers.ts:475-482` |
| [`WaveGate`](#interface-WaveGate) | type | ×0 | ×0 | `flaky`: the failing test names (else the commands) of the steps that failed and then passed on their rerun; absent… | `src/frontend/lib/factory-answers/answers.ts:196` |
| [`WaveMerge`](#interface-WaveMerge) | type | ×0 | ×0 | The commit range that reached the target: the wave's one commit, `to`, with `ref`, the ref that keeps its task commits,… | `src/frontend/lib/factory-answers/answers.ts:201` |
| [`WaveOverrides`](#interface-WaveOverrides) | type | ×0 | ×0 | The settings `waves.start` got, stored with the wave. Its tasks start with `models` and `maxRounds` from them, `branch`… | `src/frontend/lib/factory-answers/answers.ts:139` |
| [`WaveParallelism`](#interface-WaveParallelism) | type | ×0 | ×0 | Sum of a wave's rows' known wallMs over its wall time; `coders*` from the table's flow. | `src/frontend/lib/factory-answers/answers.ts:593` |
| [`WaveReason`](#interface-WaveReason) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:134` |
| [`WaveTaskState`](#interface-WaveTaskState) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:341` |
| [`WaveTime`](#interface-WaveTime) | type | ×0 | ×0 | Wall time in ms. Parallel tasks sum, so the parts may exceed `total` (from its first `building` to its end or now). | `src/frontend/lib/factory-answers/answers.ts:262` |
| [`WaveUpdate`](#interface-WaveUpdate) | type | ×0 | ×0 | One `update` event as `waves.get` shows it: the task's `key` (null: the wave's own) and the fields it changed. | `src/frontend/lib/factory-answers/answers.ts:203` |
| [`Window`](#interface-Window) | type | ×0 | ×0 | Which plans the per-task numbers span: `all` and `listed` every plan given (`listed`: a listing's window of `ms`),… | `src/frontend/lib/factory-answers/answers.ts:783` |
| [`WorkspaceState`](#interface-WorkspaceState) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:800` |
| [`WorkspaceSync`](#interface-WorkspaceSync) | type | ×0 | ×0 | The answer of `workspaces.sync`; `reinstalled`: the package directories reinstalled. | `src/frontend/lib/factory-answers/answers.ts:836` |

<a id="interface-AgentType"></a>

**`AgentType`** · `src/frontend/lib/factory-answers/answers.ts:377` · type · ×9 files · ×19 uses

```ts
export type AgentType
```

<a id="interface-Tier"></a>

**`Tier`** · `src/frontend/lib/factory-answers/answers.ts:95` · type · ×4 files · ×5 uses

```ts
export type Tier
```

<a id="interface-AgentRow"></a>

**`AgentRow`** · `src/frontend/lib/factory-answers/answers.ts:665-681` · interface · ×3 files · ×6 uses

```ts
export interface AgentRow extends AgentRun
```

One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it.

<a id="interface-BrainstormAnswer"></a>

**`BrainstormAnswer`** · `src/frontend/lib/factory-answers/answers.ts:705` · type · ×3 files · ×5 uses

```ts
export type BrainstormAnswer
```

The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs and its relation graph.

<a id="interface-BrainstormRecordName"></a>

**`BrainstormRecordName`** · `src/frontend/lib/factory-answers/answers.ts:349` · type · ×3 files · ×15 uses

```ts
export type BrainstormRecordName
```

<a id="interface-Insights"></a>

**`Insights`** · `src/frontend/lib/factory-answers/answers.ts:626-657` · interface · ×3 files · ×7 uses

```ts
export interface Insights
```

The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave, `trend` only for all.

<a id="interface-MapAgentView"></a>

**`MapAgentView`** · `src/frontend/lib/factory-answers/answers.ts:848-856` · interface · ×3 files · ×5 uses

```ts
export interface MapAgentView
```

`note` only when the map cannot be read: then `parts` is empty.

<a id="interface-AgentLaunch"></a>

**`AgentLaunch`** · `src/frontend/lib/factory-answers/answers.ts:37-43` · interface · ×2 files · ×2 uses

```ts
export interface AgentLaunch
```

One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed.

<a id="interface-BrainstormItem"></a>

**`BrainstormItem`** · `src/frontend/lib/factory-answers/answers.ts:14` · type · ×2 files · ×2 uses

```ts
export type BrainstormItem
```

A brainstorm record's item as memory-store stores it: its record's fields beside these.

<a id="interface-CONTEXT_PART_KINDS"></a>

**`CONTEXT_PART_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:543` · constant · ×2 files · ×3 uses

```ts
export const CONTEXT_PART_KINDS
```

Every kind of part in an agent's first context.

<a id="interface-FiveNumbers"></a>

**`FiveNumbers`** · `src/frontend/lib/factory-answers/answers.ts:522` · type · ×2 files · ×2 uses

```ts
export type FiveNumbers
```

Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default).

<a id="interface-GraphCommit"></a>

**`GraphCommit`** · `src/frontend/lib/factory-answers/answers.ts:359` · type · ×2 files · ×3 uses

```ts
export type GraphCommit
```

A merged task's commit: git's short hash and its subject line.

<a id="interface-MapViewPart"></a>

**`MapViewPart`** · `src/frontend/lib/factory-answers/answers.ts:846` · type · ×2 files · ×5 uses

```ts
export type MapViewPart
```

One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always part.

<a id="interface-MapViewRole"></a>

**`MapViewRole`** · `src/frontend/lib/factory-answers/answers.ts:842` · type · ×2 files · ×4 uses

```ts
export type MapViewRole
```

<a id="interface-OrchestratorView"></a>

**`OrchestratorView`** · `src/frontend/lib/factory-answers/answers.ts:686-703` · interface · ×2 files · ×2 uses

```ts
export interface OrchestratorView
```

A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of
writing. `context`: the tokens its session holds now.

<a id="interface-PlanAnswer"></a>

**`PlanAnswer`** · `src/frontend/lib/factory-answers/answers.ts:344` · type · ×2 files · ×3 uses

```ts
export type PlanAnswer
```

The answer of `plans.get`.

<a id="interface-RUNTIME_PARTS"></a>

**`RUNTIME_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:566` · constant · ×2 files · ×2 uses

```ts
export const RUNTIME_PARTS
```

A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`.

<a id="interface-RoleContext"></a>

**`RoleContext`** · `src/frontend/lib/factory-answers/answers.ts:558-563` · type · ×2 files · ×4 uses

```ts
export type RoleContext
```

Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no launch recorded in scope.

<a id="interface-RoleInsight"></a>

**`RoleInsight`** · `src/frontend/lib/factory-answers/answers.ts:528-541` · interface · ×2 files · ×3 uses

```ts
export interface RoleInsight
```

One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a separate total.

<a id="interface-RoleSum"></a>

**`RoleSum`** · `src/frontend/lib/factory-answers/answers.ts:468-473` · interface · ×2 files · ×3 uses

```ts
export interface RoleSum
```

Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and `cost` as `sumKnown`.

<a id="interface-RuntimeBreakdown"></a>

**`RuntimeBreakdown`** · `src/frontend/lib/factory-answers/answers.ts:570-576` · type · ×2 files · ×4 uses

```ts
export type RuntimeBreakdown
```

<a id="interface-SpecificationOutcome"></a>

**`SpecificationOutcome`** · `src/frontend/lib/factory-answers/answers.ts:614-620` · type · ×2 files · ×8 uses

```ts
export type SpecificationOutcome
```

A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null while a wave runs.

<a id="interface-TIERS"></a>

**`TIERS`** · `src/frontend/lib/factory-answers/answers.ts:94` · constant · ×2 files · ×2 uses

```ts
export const TIERS
```

The model tiers a project names; `roles` say which role runs on which.

<a id="interface-Usage"></a>

**`Usage`** · `src/frontend/lib/factory-answers/answers.ts:105` · type · ×2 files · ×2 uses

```ts
export type Usage
```

Tokens and cost (dollars) of model calls; `input` is uncached input tokens.

<a id="interface-WaveView"></a>

**`WaveView`** · `src/frontend/lib/factory-answers/answers.ts:207-260` · interface · ×2 files · ×3 uses

```ts
export interface WaveView extends Omit<WaveDeclaration, "overrides" | "after" | "base" | "contracts">
```

A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks.

<a id="interface-WavesListAnswer"></a>

**`WavesListAnswer`** · `src/frontend/lib/factory-answers/answers.ts:712` · type · ×2 files · ×2 uses

```ts
export type WavesListAnswer
```

The answer of `waves.list`.
- `brainstormRef`: the brainstorm of the session `origin`; null without a brainstorm session's `origin`
- `brainstorm`: what `brainstormRef` names, in full; null with it, and in a `brief` answer
- `workspaces`: the open workspaces of the listing's repository, every open one without a repository

<a id="interface-ArchitectView"></a>

**`ArchitectView`** · `src/frontend/lib/factory-answers/answers.ts:311-321` · interface · ×1 files · ×1 uses

```ts
export interface ArchitectView
```

The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file;
`time` (ms) null: an interrupted turn has none to end at.

<a id="interface-BrainstormGraph"></a>

**`BrainstormGraph`** · `src/frontend/lib/factory-answers/answers.ts:373` · type · ×1 files · ×1 uses

```ts
export type BrainstormGraph
```

<a id="interface-BrainstormLog"></a>

**`BrainstormLog`** · `src/frontend/lib/factory-answers/answers.ts:350` · type · ×1 files · ×1 uses

```ts
export type BrainstormLog
```

<a id="interface-ContextPartKind"></a>

**`ContextPartKind`** · `src/frontend/lib/factory-answers/answers.ts:544` · type · ×1 files · ×1 uses

```ts
export type ContextPartKind
```

<a id="interface-ErrorLog"></a>

**`ErrorLog`** · `src/frontend/lib/factory-answers/answers.ts:606-611` · type · ×1 files · ×3 uses

```ts
export type ErrorLog
```

Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider` them per provider ("unknown" for null).

<a id="interface-FactoryTree"></a>

**`FactoryTree`** · `src/frontend/lib/factory-answers/answers.ts:764-771` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTree
```

<a id="interface-GATE_KINDS"></a>

**`GATE_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:545` · constant · ×1 files · ×1 uses

```ts
export const GATE_KINDS
```

<a id="interface-GateKind"></a>

**`GateKind`** · `src/frontend/lib/factory-answers/answers.ts:546` · type · ×1 files · ×1 uses

```ts
export type GateKind
```

<a id="interface-GateTime"></a>

**`GateTime`** · `src/frontend/lib/factory-answers/answers.ts:569` · type · ×1 files · ×1 uses

```ts
export type GateTime
```

Summed over gate facts; parallel gates overlap, so not part of the partition.

<a id="interface-GraphNode"></a>

**`GraphNode`** · `src/frontend/lib/factory-answers/answers.ts:372` · type · ×1 files · ×1 uses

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

<a id="interface-GraphNodeKind"></a>

**`GraphNodeKind`** · `src/frontend/lib/factory-answers/answers.ts:352` · type · ×1 files · ×3 uses

```ts
export type GraphNodeKind
```

<a id="interface-GraphSpan"></a>

**`GraphSpan`** · `src/frontend/lib/factory-answers/answers.ts:357` · type · ×1 files · ×2 uses

```ts
export type GraphSpan
```

ISO times; `end` null while it runs or does not rest, never earlier than `start`.

<a id="interface-GraphStatus"></a>

**`GraphStatus`** · `src/frontend/lib/factory-answers/answers.ts:353` · type · ×1 files · ×1 uses

```ts
export type GraphStatus
```

<a id="interface-GraphTokens"></a>

**`GraphTokens`** · `src/frontend/lib/factory-answers/answers.ts:355` · type · ×1 files · ×2 uses

```ts
export type GraphTokens
```

`input` the uncached input: the four never overlap.

<a id="interface-InsightLane"></a>

**`InsightLane`** · `src/frontend/lib/factory-answers/answers.ts:622` · type · ×1 files · ×6 uses

```ts
export type InsightLane
```

One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown.

<a id="interface-InsightOutlier"></a>

**`InsightOutlier`** · `src/frontend/lib/factory-answers/answers.ts:526` · type · ×1 files · ×4 uses

```ts
export type InsightOutlier
```

An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `<type>:<id>` handle. Never on cost.

<a id="interface-MODEL_ROLES"></a>

**`MODEL_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:96` · constant · ×1 files · ×1 uses

```ts
export const MODEL_ROLES
```

<a id="interface-OrchestrationOverhead"></a>

**`OrchestrationOverhead`** · `src/frontend/lib/factory-answers/answers.ts:587-590` · type · ×1 files · ×2 uses

```ts
export type OrchestrationOverhead
```

Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to its first task's start.

<a id="interface-PROVIDER_EVENT_KINDS"></a>

**`PROVIDER_EVENT_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:547` · constant · ×1 files · ×1 uses

```ts
export const PROVIDER_EVENT_KINDS
```

<a id="interface-ParallelismInsight"></a>

**`ParallelismInsight`** · `src/frontend/lib/factory-answers/answers.ts:594` · type · ×1 files · ×2 uses

```ts
export type ParallelismInsight
```

<a id="interface-PlanView"></a>

**`PlanView`** · `src/frontend/lib/factory-answers/answers.ts:299-306` · interface · ×1 files · ×1 uses

```ts
export interface PlanView
```

A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.
`usage`: `runsUsage` of its agents, cost in dollars; null: none known.

<a id="interface-ProviderEventKind"></a>

**`ProviderEventKind`** · `src/frontend/lib/factory-answers/answers.ts:548` · type · ×1 files · ×1 uses

```ts
export type ProviderEventKind
```

<a id="interface-RoleWaiting"></a>

**`RoleWaiting`** · `src/frontend/lib/factory-answers/answers.ts:602` · type · ×1 files · ×3 uses

```ts
export type RoleWaiting
```

waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first.

<a id="interface-Roles"></a>

**`Roles`** · `src/frontend/lib/factory-answers/answers.ts:99` · type · ×1 files · ×1 uses

```ts
export type Roles
```

<a id="interface-SessionFigures"></a>

**`SessionFigures`** · `src/frontend/lib/factory-answers/answers.ts:390-411` · interface · ×1 files · ×1 uses

```ts
export interface SessionFigures
```

What an agent's session files give, summed over its sessions.

<a id="interface-State"></a>

**`State`** · `src/frontend/lib/factory-answers/answers.ts:23` · type · ×1 files · ×1 uses

```ts
export type State
```

`waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
verdict comes as `/factory reviewed`.

<a id="interface-TASK_ROLES"></a>

**`TASK_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:91` · constant · ×1 files · ×1 uses

```ts
export const TASK_ROLES
```

Which system prompt a task's agent starts with; absent: coder.

<a id="interface-TaskRole"></a>

**`TaskRole`** · `src/frontend/lib/factory-answers/answers.ts:92` · type · ×1 files · ×1 uses

```ts
export type TaskRole
```

<a id="interface-ToolFailures"></a>

**`ToolFailures`** · `src/frontend/lib/factory-answers/answers.ts:597` · type · ×1 files · ×2 uses

```ts
export type ToolFailures
```

Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures.

<a id="interface-ToolInputShare"></a>

**`ToolInputShare`** · `src/frontend/lib/factory-answers/answers.ts:584` · type · ×1 files · ×2 uses

```ts
export type ToolInputShare
```

Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first.

<a id="interface-TreeRow"></a>

**`TreeRow`** · `src/frontend/lib/factory-answers/answers.ts:722-755` · interface · ×1 files · ×1 uses

```ts
export interface TreeRow
```

<a id="interface-TrendPoint"></a>

**`TrendPoint`** · `src/frontend/lib/factory-answers/answers.ts:624` · type · ×1 files · ×2 uses

```ts
export type TrendPoint
```

One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks.

<a id="interface-TypeTotal"></a>

**`TypeTotal`** · `src/frontend/lib/factory-answers/answers.ts:781` · type · ×1 files · ×1 uses

```ts
export type TypeTotal
```

<a id="interface-Unknown"></a>

**`Unknown`** · `src/frontend/lib/factory-answers/answers.ts:659-663` · interface · ×1 files · ×1 uses

```ts
export interface Unknown
```

Data a derivation could not know; `why`: one line.

<a id="interface-WaveReview"></a>

**`WaveReview`** · `src/frontend/lib/factory-answers/answers.ts:180-192` · type · ×1 files · ×1 uses

```ts
export type WaveReview
```

<a id="interface-WaveStage"></a>

**`WaveStage`** · `src/frontend/lib/factory-answers/answers.ts:133` · type · ×1 files · ×1 uses

```ts
export type WaveStage
```

<a id="interface-WaveState"></a>

**`WaveState`** · `src/frontend/lib/factory-answers/answers.ts:342` · type · ×1 files · ×1 uses

```ts
export type WaveState
```

<a id="interface-WaveTable"></a>

**`WaveTable`** · `src/frontend/lib/factory-answers/answers.ts:483-495` · interface · ×1 files · ×3 uses

```ts
export interface WaveTable
```

<a id="interface-WaveTableRow"></a>

**`WaveTableRow`** · `src/frontend/lib/factory-answers/answers.ts:446-466` · interface · ×1 files · ×5 uses

```ts
export interface WaveTableRow
```

One agent of a wave.

<a id="interface-WorkspaceView"></a>

**`WorkspaceView`** · `src/frontend/lib/factory-answers/answers.ts:802-832` · type · ×1 files · ×1 uses

```ts
export type WorkspaceView
```

The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`.

<a id="interface-WorkspacesListAnswer"></a>

**`WorkspacesListAnswer`** · `src/frontend/lib/factory-answers/answers.ts:834` · type · ×1 files · ×1 uses

```ts
export type WorkspacesListAnswer
```

The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s.

<a id="interface-ANSWER_VERSIONS"></a>

**`ANSWER_VERSIONS`** · `src/frontend/lib/factory-answers/answers.ts:12` · constant · ×0 files · ×0 uses

```ts
export const ANSWER_VERSIONS
```

The current version of each published answer; a break of `brainstorm.get` raises `waves.list` too, which nests it.

<a id="interface-AgentRun"></a>

**`AgentRun`** · `src/frontend/lib/factory-answers/answers.ts:497-518` · interface · ×0 files · ×0 uses

```ts
export interface AgentRun
```

One agent, wherever it ran (contract `metrics`).

<a id="interface-AgentTable"></a>

**`AgentTable`** · `src/frontend/lib/factory-answers/answers.ts:772-780` · interface · ×0 files · ×0 uses

```ts
export interface AgentTable
```

<a id="interface-ArchitectTurnView"></a>

**`ArchitectTurnView`** · `src/frontend/lib/factory-answers/answers.ts:323` · type · ×0 files · ×0 uses

```ts
export type ArchitectTurnView
```

`specifications`: a done turn's contracts per specification, else empty.

<a id="interface-BRAINSTORM_RECORDS"></a>

**`BRAINSTORM_RECORDS`** · `src/frontend/lib/factory-answers/answers.ts:348` · constant · ×0 files · ×0 uses

```ts
export const BRAINSTORM_RECORDS
```

<a id="interface-BrainstormLook"></a>

**`BrainstormLook`** · `src/frontend/lib/factory-answers/answers.ts:351` · type · ×0 files · ×0 uses

```ts
export type BrainstormLook
```

<a id="interface-CoderFigures"></a>

**`CoderFigures`** · `src/frontend/lib/factory-answers/answers.ts:412-421` · interface · ×0 files · ×0 uses

```ts
export interface CoderFigures
```

<a id="interface-DecisionAsk"></a>

**`DecisionAsk`** · `src/frontend/lib/factory-answers/answers.ts:129` · type · ×0 files · ×0 uses

```ts
export type DecisionAsk
```

The structured fields of an ask to the supervisor. `default`: the label of the option taken when nobody answers.

<a id="interface-DecisionOption"></a>

**`DecisionOption`** · `src/frontend/lib/factory-answers/answers.ts:127` · type · ×0 files · ×0 uses

```ts
export type DecisionOption
```

One way to decide an ask; exactly one option of an ask is `recommended: true`.

<a id="interface-ErrorRow"></a>

**`ErrorRow`** · `src/frontend/lib/factory-answers/answers.ts:604` · type · ×0 files · ×0 uses

```ts
export type ErrorRow
```

<a id="interface-FEEDBACK_KINDS"></a>

**`FEEDBACK_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:108` · constant · ×0 files · ×0 uses

```ts
export const FEEDBACK_KINDS
```

<a id="interface-FINAL_SCOUT_STATES"></a>

**`FINAL_SCOUT_STATES`** · `src/frontend/lib/factory-answers/answers.ts:121` · constant · ×0 files · ×0 uses

```ts
export const FINAL_SCOUT_STATES: readonly ScoutState[]
```

<a id="interface-FeedbackEntry"></a>

**`FeedbackEntry`** · `src/frontend/lib/factory-answers/answers.ts:110-119` · interface · ×0 files · ×0 uses

```ts
export interface FeedbackEntry
```

<a id="interface-FeedbackKind"></a>

**`FeedbackKind`** · `src/frontend/lib/factory-answers/answers.ts:109` · type · ×0 files · ×0 uses

```ts
export type FeedbackKind
```

<a id="interface-Finding"></a>

**`Finding`** · `src/frontend/lib/factory-answers/answers.ts:44-51` · interface · ×0 files · ×0 uses

```ts
export interface Finding
```

<a id="interface-GraphAgent"></a>

**`GraphAgent`** · `src/frontend/lib/factory-answers/answers.ts:361` · type · ×0 files · ×0 uses

```ts
export type GraphAgent
```

An agent node's launch (null while none is recorded), first-request cache share and its `contexts.get` handle.

<a id="interface-InputTokens"></a>

**`InputTokens`** · `src/frontend/lib/factory-answers/answers.ts:386` · type · ×0 files · ×0 uses

```ts
export type InputTokens
```

Input tokens by kind, as reported; `uncached` is `Usage.input`.

<a id="interface-InsightTask"></a>

**`InsightTask`** · `src/frontend/lib/factory-answers/answers.ts:524` · type · ×0 files · ×0 uses

```ts
export type InsightTask
```

A task of the scope that left `pending`. `cost`: its own runs and its scouts', its reviews not counted; `rounds`: 0 without a coder or documenter row.

<a id="interface-LaunchComposition"></a>

**`LaunchComposition`** · `src/frontend/lib/factory-answers/answers.ts:556` · type · ×0 files · ×0 uses

```ts
export type LaunchComposition
```

Launch contexts of a role: chars summed over `launches`, `share` of their sum.

<a id="interface-MAP_VIEW_ROLES"></a>

**`MAP_VIEW_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:841` · constant · ×0 files · ×0 uses

```ts
export const MAP_VIEW_ROLES
```

`orchestrator` stands for the orchestrator and the architect, `coder` for every role launched on a task's paths.

<a id="interface-MapCoverage"></a>

**`MapCoverage`** · `src/frontend/lib/factory-answers/answers.ts:550` · type · ×0 files · ×0 uses

```ts
export type MapCoverage
```

File counts of a repository's map by state.

<a id="interface-MapPartKind"></a>

**`MapPartKind`** · `src/frontend/lib/factory-answers/answers.ts:844` · type · ×0 files · ×0 uses

```ts
export type MapPartKind
```

`always`: in every launch context of the role; `on-demand`: in a launch whose goal or task names the directory.

<a id="interface-MergeData"></a>

**`MergeData`** · `src/frontend/lib/factory-answers/answers.ts:73-81` · interface · ×0 files · ×0 uses

```ts
export interface MergeData
```

<a id="interface-MinorFinding"></a>

**`MinorFinding`** · `src/frontend/lib/factory-answers/answers.ts:65-72` · interface · ×0 files · ×0 uses

```ts
export interface MinorFinding
```

A minor finding as stored (`TaskView.minors`, `WaveView.minors`): never starts a round, kept with its review's round.

<a id="interface-ModelRole"></a>

**`ModelRole`** · `src/frontend/lib/factory-answers/answers.ts:97` · type · ×0 files · ×0 uses

```ts
export type ModelRole
```

<a id="interface-NoteData"></a>

**`NoteData`** · `src/frontend/lib/factory-answers/answers.ts:83-89` · interface · ×0 files · ×0 uses

```ts
export interface NoteData
```

A coder's note (`factory_note`); `task`: the wave task a handover goes to.

<a id="interface-OrchestratorFigures"></a>

**`OrchestratorFigures`** · `src/frontend/lib/factory-answers/answers.ts:422-430` · interface · ×0 files · ×0 uses

```ts
export interface OrchestratorFigures
```

<a id="interface-OutputTokens"></a>

**`OutputTokens`** · `src/frontend/lib/factory-answers/answers.ts:384` · type · ×0 files · ×0 uses

```ts
export type OutputTokens
```

Output tokens by kind. `reasoning`: as the provider reported it (`usage.reasoning`, 0 when absent); `toolArguments`: estimated; `text`: the rest of `total`, never below 0.

<a id="interface-PLAN_MAP_KEYS"></a>

**`PLAN_MAP_KEYS`** · `src/frontend/lib/factory-answers/answers.ts:719` · constant · ×0 files · ×0 uses

```ts
export const PLAN_MAP_KEYS
```

<a id="interface-PerTask"></a>

**`PerTask`** · `src/frontend/lib/factory-answers/answers.ts:788-796` · interface · ×0 files · ×0 uses

```ts
export interface PerTask
```

Per done task of the window's plans, each over the same tasks: `cost` and `time` the means of the tasks' own,
`allInCost` the plans' whole cost, `throughput` the plans' durations; null without a done task or with an unknown member.

<a id="interface-PlanMap"></a>

**`PlanMap`** · `src/frontend/lib/factory-answers/answers.ts:721` · type · ×0 files · ×0 uses

```ts
export type PlanMap
```

A plan's map numbers, summed over its stores' map reports.

<a id="interface-PlanSpecification"></a>

**`PlanSpecification`** · `src/frontend/lib/factory-answers/answers.ts:325-336` · interface · ×0 files · ×0 uses

```ts
export interface PlanSpecification
```

One brainstorm specification of the plan, as stored on its record; ids `specification-<n>`.

<a id="interface-PlanStageFields"></a>

**`PlanStageFields`** · `src/frontend/lib/factory-answers/answers.ts:338` · type · ×0 files · ×0 uses

```ts
export type PlanStageFields
```

What a plan's answers carry of its state besides the waves.

<a id="interface-PlanState"></a>

**`PlanState`** · `src/frontend/lib/factory-answers/answers.ts:277-293` · interface · ×0 files · ×0 uses

```ts
export interface PlanState
```

<a id="interface-PointsSummary"></a>

**`PointsSummary`** · `src/frontend/lib/factory-answers/answers.ts:264-273` · interface · ×0 files · ×0 uses

```ts
export interface PointsSummary
```

The counts of a merged wave's points (`points` event, `WaveFold.points`).

<a id="interface-ROUND_TRIGGERS"></a>

**`ROUND_TRIGGERS`** · `src/frontend/lib/factory-answers/answers.ts:380` · constant · ×0 files · ×0 uses

```ts
export const ROUND_TRIGGERS
```

What opened a task's round.

<a id="interface-ReviewerFigures"></a>

**`ReviewerFigures`** · `src/frontend/lib/factory-answers/answers.ts:431-440` · interface · ×0 files · ×0 uses

```ts
export interface ReviewerFigures
```

<a id="interface-RoundTrigger"></a>

**`RoundTrigger`** · `src/frontend/lib/factory-answers/answers.ts:381` · type · ×0 files · ×0 uses

```ts
export type RoundTrigger
```

<a id="interface-RuntimeInsight"></a>

**`RuntimeInsight`** · `src/frontend/lib/factory-answers/answers.ts:578-581` · type · ×0 files · ×0 uses

```ts
export type RuntimeInsight
```

`breakdown` null: the wave predates the run facts; `total`: the covered waves' breakdowns summed, null: none covered.

<a id="interface-RuntimePart"></a>

**`RuntimePart`** · `src/frontend/lib/factory-answers/answers.ts:567` · type · ×0 files · ×0 uses

```ts
export type RuntimePart
```

<a id="interface-SLOT_NAMES"></a>

**`SLOT_NAMES`** · `src/frontend/lib/factory-answers/answers.ts:122` · constant · ×0 files · ×0 uses

```ts
export const SLOT_NAMES
```

<a id="interface-ScoutFigures"></a>

**`ScoutFigures`** · `src/frontend/lib/factory-answers/answers.ts:441-444` · interface · ×0 files · ×0 uses

```ts
export interface ScoutFigures
```

<a id="interface-ScoutRow"></a>

**`ScoutRow`** · `src/frontend/lib/factory-answers/answers.ts:205` · type · ×0 files · ×0 uses

```ts
export type ScoutRow
```

A scout as a view row: `usage` its own calls (cost in dollars, unrounded; null: unknown), `context` the tokens its session holds now.

<a id="interface-ScoutState"></a>

**`ScoutState`** · `src/frontend/lib/factory-answers/answers.ts:120` · type · ×0 files · ×0 uses

```ts
export type ScoutState
```

<a id="interface-Settings"></a>

**`Settings`** · `src/frontend/lib/factory-answers/answers.ts:25-35` · interface · ×0 files · ×0 uses

```ts
export interface Settings
```

<a id="interface-SettingsSource"></a>

**`SettingsSource`** · `src/frontend/lib/factory-answers/answers.ts:103` · type · ×0 files · ×0 uses

```ts
export type SettingsSource
```

Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch.

<a id="interface-Severity"></a>

**`Severity`** · `src/frontend/lib/factory-answers/answers.ts:24` · type · ×0 files · ×0 uses

```ts
export type Severity
```

<a id="interface-SlotName"></a>

**`SlotName`** · `src/frontend/lib/factory-answers/answers.ts:123` · type · ×0 files · ×0 uses

```ts
export type SlotName
```

<a id="interface-SlotWait"></a>

**`SlotWait`** · `src/frontend/lib/factory-answers/answers.ts:125` · type · ×0 files · ×0 uses

```ts
export type SlotWait
```

What a runner waits for: a test-slots queue or a pi-slot.

<a id="interface-SpecificationContracts"></a>

**`SpecificationContracts`** · `src/frontend/lib/factory-answers/answers.ts:294` · type · ×0 files · ×0 uses

```ts
export type SpecificationContracts
```

<a id="interface-SpecificationState"></a>

**`SpecificationState`** · `src/frontend/lib/factory-answers/answers.ts:340` · type · ×0 files · ×0 uses

```ts
export type SpecificationState
```

`waves`: the tags of the plan's waves that name the specification, oldest first. `cost`: the sum of their known costs (dollars), null when none is known.

<a id="interface-StoredSettings"></a>

**`StoredSettings`** · `src/frontend/lib/factory-answers/answers.ts:101` · type · ×0 files · ×0 uses

```ts
export type StoredSettings
```

Settings as stored or given: every key optional.

<a id="interface-THINKING_LEVELS"></a>

**`THINKING_LEVELS`** · `src/frontend/lib/factory-answers/answers.ts:141` · constant · ×0 files · ×0 uses

```ts
export const THINKING_LEVELS
```

The thinking levels of a wave's orchestrator, lowest first.

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/lib/factory-answers/answers.ts:142` · type · ×0 files · ×0 uses

```ts
export type ThinkingLevel
```

<a id="interface-TierModels"></a>

**`TierModels`** · `src/frontend/lib/factory-answers/answers.ts:98` · type · ×0 files · ×0 uses

```ts
export type TierModels
```

<a id="interface-TimeShare"></a>

**`TimeShare`** · `src/frontend/lib/factory-answers/answers.ts:553` · type · ×0 files · ×0 uses

```ts
export type TimeShare
```

ms and its share (0..1) of the whole it is part of; share null when that whole is 0.

<a id="interface-Timeout"></a>

**`Timeout`** · `src/frontend/lib/factory-answers/answers.ts:107` · type · ×0 files · ×0 uses

```ts
export type Timeout
```

A limit a step ran into: what timed out, after how long.

<a id="interface-ToolProbes"></a>

**`ToolProbes`** · `src/frontend/lib/factory-answers/answers.ts:599` · type · ×0 files · ×0 uses

```ts
export type ToolProbes
```

Probes of a tool, from the tool-failure logs.

<a id="interface-ToolUse"></a>

**`ToolUse`** · `src/frontend/lib/factory-answers/answers.ts:388` · type · ×0 files · ×0 uses

```ts
export type ToolUse
```

One tool's calls by one agent: `outTokens` their arguments written, `inTokens` their results read, both estimated.

<a id="interface-TreeCount"></a>

**`TreeCount`** · `src/frontend/lib/factory-answers/answers.ts:718` · type · ×0 files · ×0 uses

```ts
export type TreeCount
```

`<done>/<total> tasks` or `<done>/<total> specifications`.

<a id="interface-TreeHeader"></a>

**`TreeHeader`** · `src/frontend/lib/factory-answers/answers.ts:756-763` · interface · ×0 files · ×0 uses

```ts
export interface TreeHeader
```

<a id="interface-TreeMark"></a>

**`TreeMark`** · `src/frontend/lib/factory-answers/answers.ts:716` · type · ×0 files · ×0 uses

```ts
export type TreeMark
```

<a id="interface-TreeRowKind"></a>

**`TreeRowKind`** · `src/frontend/lib/factory-answers/answers.ts:713` · type · ×0 files · ×0 uses

```ts
export type TreeRowKind
```

<a id="interface-TreeRowType"></a>

**`TreeRowType`** · `src/frontend/lib/factory-answers/answers.ts:715` · type · ×0 files · ×0 uses

```ts
export type TreeRowType
```

The type column: an agent's role, or the stage of a row that is no single agent.

<a id="interface-UI_CHECK_RESULTS"></a>

**`UI_CHECK_RESULTS`** · `src/frontend/lib/factory-answers/answers.ts:52` · constant · ×0 files · ×0 uses

```ts
export const UI_CHECK_RESULTS
```

<a id="interface-UiCheck"></a>

**`UiCheck`** · `src/frontend/lib/factory-answers/answers.ts:55-63` · interface · ×0 files · ×0 uses

```ts
export interface UiCheck
```

One check a reviewer ran (or could not run) in the task's running preview; it never rejects on its own.

<a id="interface-UiCheckResult"></a>

**`UiCheckResult`** · `src/frontend/lib/factory-answers/answers.ts:53` · type · ×0 files · ×0 uses

```ts
export type UiCheckResult
```

<a id="interface-WaveDeclaration"></a>

**`WaveDeclaration`** · `src/frontend/lib/factory-answers/answers.ts:151-179` · interface · ×0 files · ×0 uses

```ts
export interface WaveDeclaration
```

Line 1 of a wave's file. `base`: the commit the wave branched from; `origin`: the declaring Pi session's id. `after`:
the ids of the waves it waits for (absent: none); such a wave is declared `queued`, its branch cut at the target's
tip: its `start` event moves it to the target's tip or to a stack commit of the waves it is stacked on, its new `base`.
A wave without `after` starts at once on `base`, even while its `proof` runs: its tasks wait for the proof to pass.

<a id="interface-WaveDependency"></a>

**`WaveDependency`** · `src/frontend/lib/factory-answers/answers.ts:144` · interface · ×0 files · ×0 uses

```ts
export interface WaveDependency
```

A cross-repository dependency of a plan wave: the primary checkout of the other repository and the full sha it is provided at.

<a id="interface-WaveFlow"></a>

**`WaveFlow`** · `src/frontend/lib/factory-answers/answers.ts:475-482` · interface · ×0 files · ×0 uses

```ts
export interface WaveFlow
```

How the wave's time flowed between its tasks and agents.

<a id="interface-WaveGate"></a>

**`WaveGate`** · `src/frontend/lib/factory-answers/answers.ts:196` · type · ×0 files · ×0 uses

```ts
export type WaveGate
```

`flaky`: the failing test names (else the commands) of the steps that failed and then passed on their rerun; absent when none.

<a id="interface-WaveMerge"></a>

**`WaveMerge`** · `src/frontend/lib/factory-answers/answers.ts:201` · type · ×0 files · ×0 uses

```ts
export type WaveMerge
```

The commit range that reached the target: the wave's one commit, `to`, with `ref`, the ref that keeps its task
commits, and `commits`, how many. A wave recorded before every wave landed as one commit has neither.

<a id="interface-WaveOverrides"></a>

**`WaveOverrides`** · `src/frontend/lib/factory-answers/answers.ts:139` · type · ×0 files · ×0 uses

```ts
export type WaveOverrides
```

The settings `waves.start` got, stored with the wave. Its tasks start with `models` and `maxRounds` from them,
`branch` = the wave's branch. A declaration recorded with `squash` keeps the key; nothing reads it.

<a id="interface-WaveParallelism"></a>

**`WaveParallelism`** · `src/frontend/lib/factory-answers/answers.ts:593` · type · ×0 files · ×0 uses

```ts
export type WaveParallelism
```

Sum of a wave's rows' known wallMs over its wall time; `coders*` from the table's flow.

<a id="interface-WaveReason"></a>

**`WaveReason`** · `src/frontend/lib/factory-answers/answers.ts:134` · type · ×0 files · ×0 uses

```ts
export type WaveReason
```

<a id="interface-WaveTaskState"></a>

**`WaveTaskState`** · `src/frontend/lib/factory-answers/answers.ts:341` · type · ×0 files · ×0 uses

```ts
export type WaveTaskState
```

<a id="interface-WaveTime"></a>

**`WaveTime`** · `src/frontend/lib/factory-answers/answers.ts:262` · type · ×0 files · ×0 uses

```ts
export type WaveTime
```

Wall time in ms. Parallel tasks sum, so the parts may exceed `total` (from its first `building` to its end or now).

<a id="interface-WaveUpdate"></a>

**`WaveUpdate`** · `src/frontend/lib/factory-answers/answers.ts:203` · type · ×0 files · ×0 uses

```ts
export type WaveUpdate
```

One `update` event as `waves.get` shows it: the task's `key` (null: the wave's own) and the fields it changed.

<a id="interface-Window"></a>

**`Window`** · `src/frontend/lib/factory-answers/answers.ts:783` · type · ×0 files · ×0 uses

```ts
export type Window
```

Which plans the per-task numbers span: `all` and `listed` every plan given (`listed`: a listing's window of `ms`), `plans` the newest `n`.

<a id="interface-WorkspaceState"></a>

**`WorkspaceState`** · `src/frontend/lib/factory-answers/answers.ts:800` · type · ×0 files · ×0 uses

```ts
export type WorkspaceState
```

<a id="interface-WorkspaceSync"></a>

**`WorkspaceSync`** · `src/frontend/lib/factory-answers/answers.ts:836` · type · ×0 files · ×0 uses

```ts
export type WorkspaceSync
```

The answer of `workspaces.sync`; `reinstalled`: the package directories reinstalled.
