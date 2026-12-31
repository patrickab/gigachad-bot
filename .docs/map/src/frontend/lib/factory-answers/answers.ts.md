# `src/frontend/lib/factory-answers/answers.ts`

Generated copy of the agent factory's answer types, commit title check and shared constants that the frontend reads.

The agent factory (runs coding agents in the background, checks and merges their work) publishes the shapes of its answers as files that import no package. This copy lets the frontend type tasks, waves (groups of tasks merged together), plans, brainstorms, insights, releases, workspaces, scouts, map views and the setup form of `factory.yaml`, and check a commit title as the factory does, without depending on the factory package.

Consumes:
- packages/agent-factory/src/answers.ts, copied whole below a header line by scripts/sync-factory-answers.sh

Provides:
- Types of the answers of waves.list, brainstorm.get, brainstorm.details, plans.get, insights, map.agentView, tasks.list, tasks.get, tasks.timeline, scouts.get, release.status, release.promote, figures.export, reviews.findings and reviews.texts
- Types of the findings explainer's state, the `factory.yaml` setup form and a repository's resolved settings
- The types of generated-answers.ts (findings, workspaces, work graph, `reads`), re-exported
- The commit title check with its patterns (conventional form, length, control characters, factory IDs and trailers), so a client's form can refuse what the factory refuses
- The current version number of each versioned answer
- Some closed value lists (task actions, model tiers, roles, gate kinds and the like) as runtime constants beside their types; task states and wave stages are types without a constant

Invariants:
- scripts/sync-factory-answers.sh overwrites the whole file: change the package's source, not this copy
- It imports nothing but generated-answers.ts, so a client type-checks it without Bun, node or Pi types
- A break of brainstorm.get raises waves.list too, which nests it

Facts:
- The `openapi` gate step fails while this copy differs from its source
- An installed factory release can be older than these types: fields commented as absent in older releases must be treated as optional
- An answer without a version counts as version 1
- The workspaces.get answer carries no version field although it is listed as versioned; workspaces.list carries the version of workspaces.get
- The tasks.*, scouts.get, release.* and map.agentView answers have no version entry
- A wave's `stage` is the one stored stage, while `stages` lists every stage active now
- The time parts of a wave can exceed its total because parallel tasks sum; the runtime parts in insights partition the wall time exactly

## Directory

- [`src/frontend/lib/factory-answers/`](../factory-answers.md)

## Imports

- [`src/frontend/lib/factory-answers/generated-answers.ts`](generated-answers.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPage.tsx`](../../features/factory/AgentPage.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/panel/AgentLine.tsx`](../../features/factory/panel/AgentLine.tsx.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../../features/factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/factory/panel/InsightBlockers.tsx`](../../features/factory/panel/InsightBlockers.tsx.md)
- [`src/frontend/features/factory/panel/InsightContext.tsx`](../../features/factory/panel/InsightContext.tsx.md)
- [`src/frontend/features/factory/panel/InsightHandOvers.tsx`](../../features/factory/panel/InsightHandOvers.tsx.md)
- [`src/frontend/features/factory/panel/InsightRuntime.tsx`](../../features/factory/panel/InsightRuntime.tsx.md)
- [`src/frontend/features/factory/panel/InsightSpecifications.tsx`](../../features/factory/panel/InsightSpecifications.tsx.md)
- [`src/frontend/features/factory/panel/InsightStandstills.tsx`](../../features/factory/panel/InsightStandstills.tsx.md)
- [`src/frontend/features/factory/panel/InsightSummary.tsx`](../../features/factory/panel/InsightSummary.tsx.md)
- [`src/frontend/features/factory/panel/InsightSwimlanes.tsx`](../../features/factory/panel/InsightSwimlanes.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../features/factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](../../features/factory/panel/UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](../../features/factory/panel/WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](../../features/factory/panel/brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](../../features/factory/panel/decideInbox.ts.md)
- [`src/frontend/features/factory/panel/decisionsByNodeId.ts`](../../features/factory/panel/decisionsByNodeId.ts.md)
- [`src/frontend/features/factory/panel/mapAgentView.ts`](../../features/factory/panel/mapAgentView.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`](../../features/factory/panel/planGraph/PlanGraph.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`](../../features/factory/panel/planGraph/PlanGraphCard.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`](../../features/factory/panel/planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](../../features/factory/panel/planGraph/PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](../../features/factory/panel/planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/planTree.ts`](../../features/factory/panel/planTree.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../../features/factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](../../features/factory/panel/usePlanPages.ts.md)
- [`src/frontend/features/factory/panel/waveAnalytics.ts`](../../features/factory/panel/waveAnalytics.ts.md)
- [`src/frontend/features/factory/states.ts`](../../features/factory/states.ts.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](../../features/pi/repo-map/snapRepoMapView.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../../features/pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/sessionLog.ts`](../../features/pi/session-page/sessionLog.ts.md)
- [`src/frontend/features/pi/session-page/useSessionLandings.ts`](../../features/pi/session-page/useSessionLandings.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](../client/state/factoryReads.ts.md)
- [`src/frontend/lib/client/state/factoryViews.ts`](../client/state/factoryViews.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../domain/factory.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answer-samples.ts`](answer-samples.ts.md)
- [`src/frontend/lib/factory-answers/detail-text.ts`](detail-text.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentType`](#interface-AgentType) | type | ×11 | ×25 |  | `src/frontend/lib/factory-answers/answers.ts:786` |
| [`WorkGraph`](generated-answers.ts.md#interface-WorkGraph) | re-export | ×10 | ×17 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`BrainstormSettledPlan`](#interface-BrainstormSettledPlan) | type | ×5 | ×6 | An ended plan as its closed row shows it. | `src/frontend/lib/factory-answers/answers.ts:1399-1410` |
| [`WorkNode`](generated-answers.ts.md#interface-WorkNode) | re-export | ×5 | ×46 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`Tier`](#interface-Tier) | type | ×4 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:206` |
| [`AgentRow`](#interface-AgentRow) | interface | ×3 | ×7 | One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it. | `src/frontend/lib/factory-answers/answers.ts:1357-1373` |
| [`BrainstormRecordName`](#interface-BrainstormRecordName) | type | ×3 | ×14 |  | `src/frontend/lib/factory-answers/answers.ts:713` |
| [`ConfigForm`](#interface-ConfigForm) | interface | ×3 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:1723-1741` |
| [`FormChange`](#interface-FormChange) | interface | ×3 | ×2 | One changed value: `yaml` is a section's text, `value` any other; neither or null takes the key out of the file. | `src/frontend/lib/factory-answers/answers.ts:1717-1721` |
| [`MapAgentView`](#interface-MapAgentView) | interface | ×3 | ×7 | `note` only when the map cannot be read: then `parts` is empty. | `src/frontend/lib/factory-answers/answers.ts:1677-1685` |
| [`MapViewRole`](#interface-MapViewRole) | type | ×3 | ×9 |  | `src/frontend/lib/factory-answers/answers.ts:1671` |
| [`OrchestratorView`](#interface-OrchestratorView) | interface | ×3 | ×3 | A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of… | `src/frontend/lib/factory-answers/answers.ts:1378-1395` |
| [`SessionLanding`](#interface-SessionLanding) | type | ×3 | ×4 | One merge a session brought about, of `repos.landings`. | `src/frontend/lib/factory-answers/answers.ts:1692` |
| [`ShownField`](#interface-ShownField) | type | ×3 | ×7 | One field: where it stands in the file, how it is shown and what holds while it is not set (null: nothing). | `src/frontend/lib/factory-answers/answers.ts:1714` |
| [`WavesListPart`](#interface-WavesListPart) | type | ×3 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:1446` |
| [`BrainstormAnswer`](#interface-BrainstormAnswer) | type | ×2 | ×3 | The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs, its relation graph and the… | `src/frontend/lib/factory-answers/answers.ts:1397` |
| [`BrainstormDetails`](#interface-BrainstormDetails) | type | ×2 | ×2 | The answer of `brainstorm.details`; an id asked for that is unknown, or no ended plan, is left out. | `src/frontend/lib/factory-answers/answers.ts:1420-1424` |
| [`BrainstormItem`](#interface-BrainstormItem) | type | ×2 | ×2 | A brainstorm record's item as memory-store stores it: its record's fields beside these. | `src/frontend/lib/factory-answers/answers.ts:21` |
| [`COMMIT_TITLE_RE`](#interface-COMMIT_TITLE_RE) | constant | ×2 | ×2 | A conventional commit subject: the form the title of a task or wave must have. | `src/frontend/lib/factory-answers/answers.ts:718` |
| [`CONTEXT_PART_KINDS`](#interface-CONTEXT_PART_KINDS) | constant | ×2 | ×3 | Every kind of part in an agent's first context. | `src/frontend/lib/factory-answers/answers.ts:981` |
| [`FiveNumbers`](#interface-FiveNumbers) | type | ×2 | ×2 | Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default). | `src/frontend/lib/factory-answers/answers.ts:946` |
| [`GraphCommit`](#interface-GraphCommit) | type | ×2 | ×3 | A merged task's commit: git's short hash and its subject line. | `src/frontend/lib/factory-answers/answers.ts:768` |
| [`GraphTokens`](#interface-GraphTokens) | type | ×2 | ×2 | `input` the uncached input: the four never overlap. | `src/frontend/lib/factory-answers/answers.ts:764` |
| [`HandOverCounts`](#interface-HandOverCounts) | type | ×2 | ×4 | The hand-overs of one role on one path (contract hand-over-figures); null: the stored data cannot tell. | `src/frontend/lib/factory-answers/answers.ts:967-979` |
| [`InsightSummary`](#interface-InsightSummary) | type | ×2 | ×4 | What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`. | `src/frontend/lib/factory-answers/answers.ts:1216-1231` |
| [`Insights`](#interface-Insights) | interface | ×2 | ×2 | The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave,… | `src/frontend/lib/factory-answers/answers.ts:1304-1349` |
| [`MapViewPart`](#interface-MapViewPart) | type | ×2 | ×5 | One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always… | `src/frontend/lib/factory-answers/answers.ts:1675` |
| [`PlanAnswer`](#interface-PlanAnswer) | type | ×2 | ×3 | The answer of `plans.get`. `standing`: where the whole plan stands over all its repositories, as its node in… | `src/frontend/lib/factory-answers/answers.ts:708` |
| [`RUNTIME_PARTS`](#interface-RUNTIME_PARTS) | constant | ×2 | ×2 | A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`. | `src/frontend/lib/factory-answers/answers.ts:1005` |
| [`RoleContext`](#interface-RoleContext) | type | ×2 | ×4 | Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no… | `src/frontend/lib/factory-answers/answers.ts:997-1002` |
| [`RoleInsight`](#interface-RoleInsight) | interface | ×2 | ×3 | One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a… | `src/frontend/lib/factory-answers/answers.ts:952-965` |
| [`RoleSum`](#interface-RoleSum) | interface | ×2 | ×3 | Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and… | `src/frontend/lib/factory-answers/answers.ts:892-897` |
| [`RuntimeBreakdown`](#interface-RuntimeBreakdown) | type | ×2 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:1009-1015` |
| [`SpecificationOutcome`](#interface-SpecificationOutcome) | type | ×2 | ×5 | A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null… | `src/frontend/lib/factory-answers/answers.ts:1059-1065` |
| [`TIERS`](#interface-TIERS) | constant | ×2 | ×2 | The model tiers a project names, the least capable first; `roles` say which role runs on which. `cheap` is no agent's:… | `src/frontend/lib/factory-answers/answers.ts:205` |
| [`TimelineKind`](#interface-TimelineKind) | type | ×2 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:189` |
| [`Usage`](#interface-Usage) | type | ×2 | ×2 | Tokens and cost (dollars) of model calls; `input` is uncached input tokens. | `src/frontend/lib/factory-answers/answers.ts:219` |
| [`WaveReview`](#interface-WaveReview) | type | ×2 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:495-513` |
| [`WaveView`](#interface-WaveView) | interface | ×2 | ×3 | A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks. | `src/frontend/lib/factory-answers/answers.ts:551-608` |
| [`WavesListAnswer`](#interface-WavesListAnswer) | type | ×2 | ×2 | The answer of `waves.list`. | `src/frontend/lib/factory-answers/answers.ts:1433` |
| [`WorkKind`](generated-answers.ts.md#interface-WorkKind) | re-export | ×2 | ×3 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`commitTitleFaults`](#interface-commitTitleFaults) | function | ×2 | ×2 | Every fault of a commit title, [] for none. | `src/frontend/lib/factory-answers/answers.ts:754-758` |
| [`AgentLaunch`](#interface-AgentLaunch) | interface | ×1 | ×1 | One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed. | `src/frontend/lib/factory-answers/answers.ts:43-49` |
| [`AnsweredFinding`](#interface-AnsweredFinding) | interface | ×1 | ×2 | A finding of a task's or wave's review as published. | `src/frontend/lib/factory-answers/answers.ts:53-60` |
| [`ArchitectView`](#interface-ArchitectView) | interface | ×1 | ×1 | The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file; `time`… | `src/frontend/lib/factory-answers/answers.ts:663-673` |
| [`BrainstormLog`](#interface-BrainstormLog) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:759` |
| [`BrainstormPlanPart`](#interface-BrainstormPlanPart) | type | ×1 | ×1 | What hangs under one ended plan: its waves, tasks, agents, points and feedback, each list in the order of the whole… | `src/frontend/lib/factory-answers/answers.ts:1418` |
| [`BrainstormSlimAnswer`](#interface-BrainstormSlimAnswer) | type | ×1 | ×1 | The answer of `brainstorm.get` with `foldEnded`: without what hangs under ended plans (`BrainstormPlanPart`), which… | `src/frontend/lib/factory-answers/answers.ts:1416` |
| [`ComparedGroup`](#interface-ComparedGroup) | type | ×1 | ×1 | The figures of the waves whose coders ran on `coderModels`; null: all waves of the side. | `src/frontend/lib/factory-answers/answers.ts:1263-1276` |
| [`ContextPartKind`](#interface-ContextPartKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:982` |
| [`ErrorLog`](#interface-ErrorLog) | type | ×1 | ×3 | Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider`… | `src/frontend/lib/factory-answers/answers.ts:1051-1056` |
| [`FiguresExport`](#interface-FiguresExport) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:1470-1482` |
| [`GATE_KINDS`](#interface-GATE_KINDS) | constant | ×1 | ×1 | `merge_batch`: one run for several merges of the queue, recorded for the merge that ran it. | `src/frontend/lib/factory-answers/answers.ts:984` |
| [`GateKind`](#interface-GateKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:985` |
| [`GateTime`](#interface-GateTime) | type | ×1 | ×1 | Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those… | `src/frontend/lib/factory-answers/answers.ts:1008` |
| [`GraphNode`](#interface-GraphNode) | type | ×1 | ×1 | `state`: a wave's stage, a task's state, an agent's status; null for a brainstorm record. `cost` (dollars, unrounded)… | `src/frontend/lib/factory-answers/answers.ts:781` |
| [`GraphNodeKind`](#interface-GraphNodeKind) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:761` |
| [`GraphSpan`](#interface-GraphSpan) | type | ×1 | ×2 | ISO times; `end` null while it runs or does not rest, never earlier than `start`. | `src/frontend/lib/factory-answers/answers.ts:766` |
| [`InsightFinding`](#interface-InsightFinding) | type | ×1 | ×2 | One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline;… | `src/frontend/lib/factory-answers/answers.ts:1212` |
| [`InsightLane`](#interface-InsightLane) | type | ×1 | ×6 | One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown. | `src/frontend/lib/factory-answers/answers.ts:1067` |
| [`InsightOutlier`](#interface-InsightOutlier) | type | ×1 | ×4 | An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `&lt;type>:&lt;id>`… | `src/frontend/lib/factory-answers/answers.ts:950` |
| [`MODEL_ROLES`](#interface-MODEL_ROLES) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:207` |
| [`MachineInsight`](#interface-MachineInsight) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:1156-1172` |
| [`MachineUsage`](#interface-MachineUsage) | type | ×1 | ×1 | Every figure is null when it could not be measured. | `src/frontend/lib/factory-answers/answers.ts:1073-1080` |
| [`OrchestrationOverhead`](#interface-OrchestrationOverhead) | type | ×1 | ×2 | Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to… | `src/frontend/lib/factory-answers/answers.ts:1026-1029` |
| [`PROVIDER_EVENT_KINDS`](#interface-PROVIDER_EVENT_KINDS) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:986` |
| [`ParallelismInsight`](#interface-ParallelismInsight) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:1033` |
| [`PlanStageFields`](#interface-PlanStageFields) | type | ×1 | ×1 | What a plan's answers carry of its state besides the waves. | `src/frontend/lib/factory-answers/answers.ts:702` |
| [`PlanView`](#interface-PlanView) | interface | ×1 | ×1 | A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.… | `src/frontend/lib/factory-answers/answers.ts:651-658` |
| [`Promotion`](#interface-Promotion) | interface | ×1 | ×1 | A promotion of the release to its repository's master head (`release.promote`). | `src/frontend/lib/factory-answers/answers.ts:401-414` |
| [`ProviderEventKind`](#interface-ProviderEventKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:987` |
| [`RATE_LIMIT_WAIT_REASON`](#interface-RATE_LIMIT_WAIT_REASON) | constant | ×1 | ×1 | Starts the reason of a `running` task whose coder waits for the provider's rate limit; the time it goes on follows. | `src/frontend/lib/factory-answers/answers.ts:167` |
| [`ReleaseStatus`](#interface-ReleaseStatus) | interface | ×1 | ×1 | `release.status`. | `src/frontend/lib/factory-answers/answers.ts:416-432` |
| [`ResolvedSettings`](#interface-ResolvedSettings) | type | ×1 | ×1 | A repository's stored settings over the factory's defaults. | `src/frontend/lib/factory-answers/answers.ts:215` |
| [`ReviewFindingsExport`](#interface-ReviewFindingsExport) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:1592-1598` |
| [`ReviewTextsExport`](#interface-ReviewTextsExport) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:1622-1628` |
| [`RoleWaiting`](#interface-RoleWaiting) | type | ×1 | ×3 | waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first. | `src/frontend/lib/factory-answers/answers.ts:1041` |
| [`Roles`](#interface-Roles) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:210` |
| [`RoundTrigger`](#interface-RoundTrigger) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:790` |
| [`ScoutAnswer`](#interface-ScoutAnswer) | type | ×1 | ×2 | The answer of `scouts.get`. | `src/frontend/lib/factory-answers/answers.ts:300` |
| [`ScoutView`](#interface-ScoutView) | interface | ×1 | ×1 | A scout as clients see it. `running`: its runner lives. `interrupted`: not final, its runner gone. | `src/frontend/lib/factory-answers/answers.ts:263-298` |
| [`SessionFigures`](#interface-SessionFigures) | interface | ×1 | ×1 | What an agent's session files give, summed over its sessions. | `src/frontend/lib/factory-answers/answers.ts:799-820` |
| [`Settings`](#interface-Settings) | interface | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:31-41` |
| [`SettingsSource`](#interface-SettingsSource) | type | ×1 | ×1 | Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch. | `src/frontend/lib/factory-answers/answers.ts:217` |
| [`Spread`](#interface-Spread) | type | ×1 | ×1 | Median and 95th percentile of the known values (linear interpolation, as `FiveNumbers`); null without one. | `src/frontend/lib/factory-answers/answers.ts:1118` |
| [`StandstillFigure`](#interface-StandstillFigure) | type | ×1 | ×5 | The standstills of a plan ("" without one) by one cause that began in one week; `ms`: summed. | `src/frontend/lib/factory-answers/answers.ts:1287-1294` |
| [`StandstillInsight`](#interface-StandstillInsight) | type | ×1 | ×1 | How often and how long waves stood still: stretches of at least 5 minutes in which nothing of a wave ran, nobody was… | `src/frontend/lib/factory-answers/answers.ts:1296-1302` |
| [`State`](#interface-State) | type | ×1 | ×1 | `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a task… | `src/frontend/lib/factory-answers/answers.ts:30` |
| [`StoredSettings`](#interface-StoredSettings) | type | ×1 | ×1 | Settings as stored or given: every key optional. | `src/frontend/lib/factory-answers/answers.ts:212` |
| [`SummaryWave`](#interface-SummaryWave) | type | ×1 | ×1 | A wave a finding or the costliest list names; `figure`: its own figure in words. | `src/frontend/lib/factory-answers/answers.ts:1210` |
| [`TASK_ROLES`](#interface-TASK_ROLES) | constant | ×1 | ×1 | Which system prompt a task's agent starts with; absent: coder. | `src/frontend/lib/factory-answers/answers.ts:202` |
| [`TaskActionName`](#interface-TaskActionName) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:311` |
| [`TaskListRow`](#interface-TaskListRow) | type | ×1 | ×1 | A task as a row of `tasks.list` with `rows`: the fields a list shows, each equal to the same field of `ListedTask`. | `src/frontend/lib/factory-answers/answers.ts:393-396` |
| [`TaskRole`](#interface-TaskRole) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:203` |
| [`TaskTime`](#interface-TaskTime) | type | ×1 | ×1 | Where a task's time went, ms, each null when its source recorded nothing; the parts need not sum to its duration. | `src/frontend/lib/factory-answers/answers.ts:1191-1208` |
| [`TaskView`](#interface-TaskView) | interface | ×1 | ×1 | A task as every client sees it. `running`: a live runner holds the task, or its launch is under way. | `src/frontend/lib/factory-answers/answers.ts:313-389` |
| [`TimelineData`](#interface-TimelineData) | interface | ×1 | ×1 | `coder` and `user`: the text of a message; the others carry the `factory-*` entry's data unchanged. | `src/frontend/lib/factory-answers/answers.ts:178-188` |
| [`TimelineEntry`](#interface-TimelineEntry) | type | ×1 | ×1 | One entry of `tasks.timeline`, discriminated on `kind`. | `src/frontend/lib/factory-answers/answers.ts:191` |
| [`ToolFailures`](#interface-ToolFailures) | type | ×1 | ×2 | Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures. | `src/frontend/lib/factory-answers/answers.ts:1036` |
| [`ToolInputShare`](#interface-ToolInputShare) | type | ×1 | ×2 | Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first. | `src/frontend/lib/factory-answers/answers.ts:1023` |
| [`TypeTotal`](#interface-TypeTotal) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:1462` |
| [`UiCheck`](#interface-UiCheck) | interface | ×1 | ×1 | One check a reviewer ran (or could not run) in the task's running preview; it never rejects on its own. | `src/frontend/lib/factory-answers/answers.ts:64-72` |
| [`Unknown`](#interface-Unknown) | interface | ×1 | ×1 | Data a derivation could not know; `why`: one line. | `src/frontend/lib/factory-answers/answers.ts:1351-1355` |
| [`UsageSum`](#interface-UsageSum) | type | ×1 | ×1 | `MachineUsage` of several launches or commands: CPU fields summed over the known, peaks the highest known, each null… | `src/frontend/lib/factory-answers/answers.ts:1139` |
| [`WAVES_LIST_FULL_PARTS`](#interface-WAVES_LIST_FULL_PARTS) | constant | ×1 | ×1 | The parts of the full answer, which a call without `parts` gets. | `src/frontend/lib/factory-answers/answers.ts:1448` |
| [`WaveComparison`](#interface-WaveComparison) | type | ×1 | ×1 | The merged waves before and after a time or a release; each side holds the group of all its waves first, then one per… | `src/frontend/lib/factory-answers/answers.ts:1278-1285` |
| [`WaveListRow`](#interface-WaveListRow) | type | ×1 | ×1 | A wave as one line of a listing: the fields of its `WaveView` that need no text of its work. The optional ones are… | `src/frontend/lib/factory-answers/answers.ts:1435-1440` |
| [`WaveMeasures`](#interface-WaveMeasures) | type | ×1 | ×1 | What one wave took and cost, apart from its waiting for earlier waves (contract insights-comparison). | `src/frontend/lib/factory-answers/answers.ts:1233-1261` |
| [`WaveStage`](#interface-WaveStage) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:436` |
| [`WaveState`](#interface-WaveState) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:706` |
| [`WaveTable`](#interface-WaveTable) | interface | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:907-919` |
| [`WaveTableRow`](#interface-WaveTableRow) | interface | ×1 | ×5 | One agent of a wave. | `src/frontend/lib/factory-answers/answers.ts:870-890` |
| [`WavesListParts`](#interface-WavesListParts) | type | ×1 | ×1 | Every part a `waves.list` call can name in `parts`: those of the full answer and three short ones. | `src/frontend/lib/factory-answers/answers.ts:1445` |
| [`WorkAction`](generated-answers.ts.md#interface-WorkAction) | re-export | ×1 | ×2 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkLink`](generated-answers.ts.md#interface-WorkLink) | re-export | ×1 | ×1 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkState`](generated-answers.ts.md#interface-WorkState) | re-export | ×1 | ×6 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkspaceView`](generated-answers.ts.md#interface-WorkspaceView) | re-export | ×1 | ×1 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkspacesListAnswer`](generated-answers.ts.md#interface-WorkspacesListAnswer) | re-export | ×1 | ×1 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`ANSWER_VERSIONS`](#interface-ANSWER_VERSIONS) | constant | ×0 | ×0 | The current version of each published answer; a break of `brainstorm.get` raises `waves.list` too, which nests it. | `src/frontend/lib/factory-answers/answers.ts:19` |
| [`AgentCaller`](#interface-AgentCaller) | type | ×0 | ×0 | Who started an agent. `id`: the task's, the wave's, the session's, the plan's store, the workspace's or, for `planner`,… | `src/frontend/lib/factory-answers/answers.ts:261` |
| [`AgentRun`](#interface-AgentRun) | interface | ×0 | ×0 | One agent, wherever it ran (contract `metrics`). | `src/frontend/lib/factory-answers/answers.ts:921-942` |
| [`AgentTable`](#interface-AgentTable) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1453-1461` |
| [`ArchitectTurnView`](#interface-ArchitectTurnView) | type | ×0 | ×0 | What a done turn handed over, else empty lists: `specifications`: the contracts per specification; `proposals`: what… | `src/frontend/lib/factory-answers/answers.ts:678-687` |
| [`BRAINSTORM_RECORDS`](#interface-BRAINSTORM_RECORDS) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:712` |
| [`BrainstormGraph`](#interface-BrainstormGraph) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:782` |
| [`BrainstormLook`](#interface-BrainstormLook) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:760` |
| [`CONTROL_CHAR_RE`](#interface-CONTROL_CHAR_RE) | constant | ×0 | ×0 | Control characters but the newline (tab included); a NUL cannot even pass as an argument. | `src/frontend/lib/factory-answers/answers.ts:721` |
| [`CoderFigures`](#interface-CoderFigures) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:821-832` |
| [`CoderTime`](#interface-CoderTime) | interface | ×0 | ×0 | Where a coder's or documenter's time went by its session, kept with the wave because session files do not outlive it. | `src/frontend/lib/factory-answers/answers.ts:834-845` |
| [`CommandFact`](#interface-CommandFact) | type | ×0 | ×0 | One measured command. | `src/frontend/lib/factory-answers/answers.ts:1088-1103` |
| [`CommandInsight`](#interface-CommandInsight) | type | ×0 | ×0 | The runs of one command on one machine in the window. A sum is over the runs whose figure is known and null when none… | `src/frontend/lib/factory-answers/answers.ts:1120-1137` |
| [`CommandUse`](#interface-CommandUse) | type | ×0 | ×0 | What a heavy command is. | `src/frontend/lib/factory-answers/answers.ts:1084` |
| [`CoreBooking`](#interface-CoreBooking) | type | ×0 | ×0 | The wait for cores before a command. | `src/frontend/lib/factory-answers/answers.ts:1086` |
| [`DecisionAsk`](#interface-DecisionAsk) | type | ×0 | ×0 | The structured fields of an ask to the supervisor. `default`: the label of the option taken when nobody answers. | `src/frontend/lib/factory-answers/answers.ts:306` |
| [`DecisionOption`](#interface-DecisionOption) | type | ×0 | ×0 | One way to decide an ask; exactly one option of an ask is `recommended: true`. | `src/frontend/lib/factory-answers/answers.ts:304` |
| [`ErrorRow`](#interface-ErrorRow) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1049` |
| [`ExplainerState`](#interface-ExplainerState) | interface | ×0 | ×0 | What the explainer of one repository's findings does (`explainers.wake`, `explainers.cleanUp`, `explainers.get`). | `src/frontend/lib/factory-answers/answers.ts:1652-1665` |
| [`FEEDBACK_KINDS`](#interface-FEEDBACK_KINDS) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:249` |
| [`FINAL_SCOUT_STATES`](#interface-FINAL_SCOUT_STATES) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:259` |
| [`FiguresAgentRow`](#interface-FiguresAgentRow) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1512-1524` |
| [`FiguresFlow`](#interface-FiguresFlow) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1485-1487` |
| [`FiguresGateRow`](#interface-FiguresGateRow) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1546-1564` |
| [`FiguresMessageRow`](#interface-FiguresMessageRow) | type | ×0 | ×0 | A message between agents of the factory's pools, a `returned` notice included. | `src/frontend/lib/factory-answers/answers.ts:1567-1587` |
| [`FiguresReviewRow`](#interface-FiguresReviewRow) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1525-1543` |
| [`FiguresTaskRow`](#interface-FiguresTaskRow) | type | ×0 | ×0 | A task that left `pending`; merged is state "done". | `src/frontend/lib/factory-answers/answers.ts:1503-1511` |
| [`FiguresWaveRow`](#interface-FiguresWaveRow) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1488-1501` |
| [`FiguresWorkspaceReviewRow`](#interface-FiguresWorkspaceReviewRow) | type | ×0 | ×0 | A workspace's review; `id` and `session` are the reviewer's session. | `src/frontend/lib/factory-answers/answers.ts:1545` |
| [`FolderWaits`](#interface-FolderWaits) | type | ×0 | ×0 | Per role with a `slot_wait` span in scope: how long its launches waited for their folder. `peakInUse` and `cap`: the… | `src/frontend/lib/factory-answers/answers.ts:1047` |
| [`FormControl`](#interface-FormControl) | type | ×0 | ×0 | `yaml`: a section without a sensible field, edited as YAML text. `commands`: argv lists, `words`: one argv or a list of… | `src/frontend/lib/factory-answers/answers.ts:1695` |
| [`FormField`](#interface-FormField) | interface | ×0 | ×0 | How a value of `factory.yaml` is shown in the setup form; every row of the factory's tables of keys and settings has to… | `src/frontend/lib/factory-answers/answers.ts:1699-1708` |
| [`FormFields`](#interface-FormFields) | type | ×0 | ×0 | The fields of one key by their path below it, `""` being the key itself. | `src/frontend/lib/factory-answers/answers.ts:1711` |
| [`FormGroup`](#interface-FormGroup) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1696` |
| [`GateData`](#interface-GateData) | type | ×0 | ×0 | A gate step of a round (`gates`), a merge (`merge_gates`) or an `after_merge` hook, as the session stores it. | `src/frontend/lib/factory-answers/answers.ts:143` |
| [`GatePhase`](#interface-GatePhase) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:116` |
| [`GateStep`](#interface-GateStep) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:103-115` |
| [`GraphAgent`](#interface-GraphAgent) | type | ×0 | ×0 | An agent node's launch (null while none is recorded), first-request cache share and its `contexts.get` handle. | `src/frontend/lib/factory-answers/answers.ts:770` |
| [`GraphStatus`](#interface-GraphStatus) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:762` |
| [`InputTokens`](#interface-InputTokens) | type | ×0 | ×0 | Input tokens by kind, as reported; `uncached` is `Usage.input`. | `src/frontend/lib/factory-answers/answers.ts:795` |
| [`InsightDay`](#interface-InsightDay) | type | ×0 | ×0 | The waves begun on one UTC day (`YYYY-MM-DD`). `tasks`: merged; `sentBackShare`: of the tasks with recorded rounds,… | `src/frontend/lib/factory-answers/answers.ts:1214` |
| [`InsightTask`](#interface-InsightTask) | type | ×0 | ×0 | A task of the scope that left `pending`. `cost`: its own runs and its scouts', its reviews not counted; `rounds`: 0… | `src/frontend/lib/factory-answers/answers.ts:948` |
| [`LaunchComposition`](#interface-LaunchComposition) | type | ×0 | ×0 | Launch contexts of a role: chars summed over `launches`, `share` of their sum. | `src/frontend/lib/factory-answers/answers.ts:995` |
| [`ListedTask`](#interface-ListedTask) | type | ×0 | ×0 | A row of `tasks.list`: the view without the texts and histories that grow with its rounds; `tasks.get` answers those. | `src/frontend/lib/factory-answers/answers.ts:391` |
| [`MAP_VIEW_ROLES`](#interface-MAP_VIEW_ROLES) | constant | ×0 | ×0 | `orchestrator` is the orchestrator, `coder` every role launched on a task's paths. | `src/frontend/lib/factory-answers/answers.ts:1670` |
| [`MachineSample`](#interface-MachineSample) | type | ×0 | ×0 | The whole machine at one moment. `heavy`: the group of all measured commands; `agents`: everything else the factory… | `src/frontend/lib/factory-answers/answers.ts:1105-1115` |
| [`MapCoverage`](#interface-MapCoverage) | type | ×0 | ×0 | File counts of a repository's map by state. | `src/frontend/lib/factory-answers/answers.ts:989` |
| [`MapPartKind`](#interface-MapPartKind) | type | ×0 | ×0 | `always`: in every launch context of the role; `on-demand`: in a launch whose goal or task names the directory. | `src/frontend/lib/factory-answers/answers.ts:1673` |
| [`MergeData`](#interface-MergeData) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:82-90` |
| [`MessageRole`](#interface-MessageRole) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1565` |
| [`MinorFinding`](#interface-MinorFinding) | interface | ×0 | ×0 | A medium finding as stored (`TaskView.minors`, `WaveView.minors`): never starts a round, kept with its review's round. | `src/frontend/lib/factory-answers/answers.ts:74-81` |
| [`ModelRole`](#interface-ModelRole) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:208` |
| [`ModelSettings`](#interface-ModelSettings) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:213` |
| [`NoteData`](#interface-NoteData) | interface | ×0 | ×0 | A coder's note, only in records from before the message pools; `task`: the wave task a handover went to. | `src/frontend/lib/factory-answers/answers.ts:194-200` |
| [`OrchestratorFigures`](#interface-OrchestratorFigures) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:846-854` |
| [`OutputTokens`](#interface-OutputTokens) | type | ×0 | ×0 | Output tokens by kind. `reasoning`: as the provider reported it (`usage.reasoning`, 0 when absent); `toolArguments`:… | `src/frontend/lib/factory-answers/answers.ts:793` |
| [`PlanSpecification`](#interface-PlanSpecification) | interface | ×0 | ×0 | One brainstorm specification of the plan, as stored on its record; ids `specification-&lt;n>`. | `src/frontend/lib/factory-answers/answers.ts:689-700` |
| [`PlanState`](#interface-PlanState) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:625-645` |
| [`PointsSummary`](#interface-PointsSummary) | interface | ×0 | ×0 | The counts of a merged wave's points (`points` event, `WaveFold.points`). | `src/frontend/lib/factory-answers/answers.ts:612-621` |
| [`PressurePoint`](#interface-PressurePoint) | type | ×0 | ×0 | One of at most 120 equal spans of the window; a span without a sample is left out. Shares are the span's means, 0..1. | `src/frontend/lib/factory-answers/answers.ts:1143-1155` |
| [`QuestionData`](#interface-QuestionData) | interface | ×0 | ×0 | What the coder asked its partner, the wave's orchestrator or its supervisor, with `intercom`. | `src/frontend/lib/factory-answers/answers.ts:169-176` |
| [`REVIEW_SCOPES`](#interface-REVIEW_SCOPES) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:487-492` |
| [`ROUND_TRIGGERS`](#interface-ROUND_TRIGGERS) | constant | ×0 | ×0 | What opened a task's round. | `src/frontend/lib/factory-answers/answers.ts:789` |
| [`ReviewData`](#interface-ReviewData) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:144-160` |
| [`ReviewFindingRow`](#interface-ReviewFindingRow) | type | ×0 | ×0 | Keyed by `review` and `finding`; the answers, settlements, ruling and point of a workspace's finding are not the… | `src/frontend/lib/factory-answers/answers.ts:1600-1620` |
| [`ReviewScope`](#interface-ReviewScope) | type | ×0 | ×0 | How much of a change a review's diff held, not what its reviewer chose to read. | `src/frontend/lib/factory-answers/answers.ts:494` |
| [`ReviewStatus`](#interface-ReviewStatus) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:117` |
| [`ReviewTextRow`](#interface-ReviewTextRow) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1629-1644` |
| [`ReviewerFigures`](#interface-ReviewerFigures) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:855-864` |
| [`RoundData`](#interface-RoundData) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:138-141` |
| [`RuntimeInsight`](#interface-RuntimeInsight) | type | ×0 | ×0 | `breakdown` null: the wave predates the run facts; `total`: the covered waves' breakdowns summed, null: none covered. | `src/frontend/lib/factory-answers/answers.ts:1017-1020` |
| [`RuntimePart`](#interface-RuntimePart) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1006` |
| [`STANDSTILL_CAUSES`](#interface-STANDSTILL_CAUSES) | constant | ×0 | ×0 | Why a building wave stands still; the first that applies, in this order. | `src/frontend/lib/factory-answers/answers.ts:529-534` |
| [`ScoutFigures`](#interface-ScoutFigures) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:865-868` |
| [`ScoutRow`](#interface-ScoutRow) | type | ×0 | ×0 | A scout as a view row: `usage` its own calls (cost in dollars, unrounded; null: unknown), `context` the tokens its… | `src/frontend/lib/factory-answers/answers.ts:527` |
| [`ScoutState`](#interface-ScoutState) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:258` |
| [`SeverityCount`](#interface-SeverityCount) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:1483` |
| [`SlotWait`](#interface-SlotWait) | type | ×0 | ×0 | What a runner waits for: cores of the machine's budget (`core-budget.ts`) or a pi-slot. | `src/frontend/lib/factory-answers/answers.ts:302` |
| [`SpecificationContracts`](#interface-SpecificationContracts) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:646` |
| [`SpecificationState`](#interface-SpecificationState) | type | ×0 | ×0 | `waves`: the tags of the plan's waves that name the specification, oldest first. `cost`: the sum of their known costs… | `src/frontend/lib/factory-answers/answers.ts:704` |
| [`Standstill`](#interface-Standstill) | type | ×0 | ×0 | A building wave of which nothing runs, nothing can start and nobody was asked (`standstillOf`). | `src/frontend/lib/factory-answers/answers.ts:537-549` |
| [`StandstillCause`](#interface-StandstillCause) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:535` |
| [`StateData`](#interface-StateData) | interface | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:161-165` |
| [`SubjectUsage`](#interface-SubjectUsage) | type | ×0 | ×0 | What worked for one subject: its agents' launches and its measured commands. | `src/frontend/lib/factory-answers/answers.ts:1141` |
| [`TASK_ACTIONS`](#interface-TASK_ACTIONS) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:310` |
| [`THINKING_LEVELS`](#interface-THINKING_LEVELS) | constant | ×0 | ×0 | The thinking levels of a wave's orchestrator, lowest first. | `src/frontend/lib/factory-answers/answers.ts:444` |
| [`TaskAgents`](#interface-TaskAgents) | interface | ×0 | ×0 | A task's launches, written once by `launchTask`: they do not change between rounds. | `src/frontend/lib/factory-answers/answers.ts:92-94` |
| [`TaskData`](#interface-TaskData) | interface | ×0 | ×0 | What the `factory-task` entry records of a task. | `src/frontend/lib/factory-answers/answers.ts:122-137` |
| [`TaskRound`](#interface-TaskRound) | type | ×0 | ×0 | One round of a task; cost in dollars. Its times and cost come from `CoderTime`, null for a wave kept without it. | `src/frontend/lib/factory-answers/answers.ts:1175-1189` |
| [`TaskViewRound`](#interface-TaskViewRound) | interface | ×0 | ×0 | A round of a task and the agents it ran with (`TaskView.rounds`). | `src/frontend/lib/factory-answers/answers.ts:96-100` |
| [`TestSelection`](#interface-TestSelection) | type | ×0 | ×0 | What a gate step said it ran: `selected` of `total` test files, or every test for `all`, the reason. | `src/frontend/lib/factory-answers/answers.ts:102` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:445` |
| [`TierModels`](#interface-TierModels) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:209` |
| [`TimeShare`](#interface-TimeShare) | type | ×0 | ×0 | ms and its share (0..1) of the whole it is part of; share null when that whole is 0. | `src/frontend/lib/factory-answers/answers.ts:992` |
| [`Timeout`](#interface-Timeout) | type | ×0 | ×0 | A limit a step ran into: what timed out, after how long. | `src/frontend/lib/factory-answers/answers.ts:248` |
| [`ToolProbes`](#interface-ToolProbes) | type | ×0 | ×0 | Probes of a tool, from the tool-failure logs. | `src/frontend/lib/factory-answers/answers.ts:1038` |
| [`ToolUse`](#interface-ToolUse) | type | ×0 | ×0 | One tool's calls by one agent: `outTokens` their arguments written, `inTokens` their results read, both estimated. | `src/frontend/lib/factory-answers/answers.ts:797` |
| [`TrendPoint`](#interface-TrendPoint) | type | ×0 | ×0 | One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks. | `src/frontend/lib/factory-answers/answers.ts:1069` |
| [`UI_CHECK_RESULTS`](#interface-UI_CHECK_RESULTS) | constant | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:61` |
| [`UiCheckResult`](#interface-UiCheckResult) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:62` |
| [`UsageSubject`](#interface-UsageSubject) | type | ×0 | ×0 | Whom a command or agent works for; every field null when unknown. | `src/frontend/lib/factory-answers/answers.ts:1082` |
| [`WAKE_REASONS`](#interface-WAKE_REASONS) | constant | ×0 | ×0 | Why a wave's orchestrator was woken for one turn. | `src/frontend/lib/factory-answers/answers.ts:221-245` |
| [`WAVES_LIST_SHORT_PARTS`](#interface-WAVES_LIST_SHORT_PARTS) | constant | ×0 | ×0 | The parts a call gets only by name. | `src/frontend/lib/factory-answers/answers.ts:1450` |
| [`WORKSPACE_ACTIONS`](#interface-WORKSPACE_ACTIONS) | constant | ×0 | ×0 | The actions whose acceptance depends on the workspace's state. | `src/frontend/lib/factory-answers/answers.ts:1649` |
| [`WakeReason`](#interface-WakeReason) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:246` |
| [`WaveDeclaration`](#interface-WaveDeclaration) | interface | ×0 | ×0 | Line 1 of a wave's file. `base`: the commit the wave branched from; `origin`: the declaring Pi session's id. `after`:… | `src/frontend/lib/factory-answers/answers.ts:454-486` |
| [`WaveDependency`](#interface-WaveDependency) | interface | ×0 | ×0 | A cross-repository dependency of a plan wave: the primary checkout of the other repository and the full sha it is… | `src/frontend/lib/factory-answers/answers.ts:447` |
| [`WaveFinding`](#interface-WaveFinding) | interface | ×0 | ×0 | A reported finding as a wave shows it; `task` null: not a task's. | `src/frontend/lib/factory-answers/answers.ts:251-257` |
| [`WaveFlow`](#interface-WaveFlow) | interface | ×0 | ×0 | How the wave's time flowed between its tasks and agents. | `src/frontend/lib/factory-answers/answers.ts:899-906` |
| [`WaveGate`](#interface-WaveGate) | type | ×0 | ×0 | `flaky`: the failing test names (else the commands) of the steps that failed and then passed on their rerun; absent… | `src/frontend/lib/factory-answers/answers.ts:517` |
| [`WaveMerge`](#interface-WaveMerge) | type | ×0 | ×0 | The commit range that reached the target: `to`, the wave's commit on the target (of a plan's wave a merge commit, else… | `src/frontend/lib/factory-answers/answers.ts:523` |
| [`WaveOverrides`](#interface-WaveOverrides) | type | ×0 | ×0 | The settings `waves.start` got, stored with the wave. Its tasks start with `models` and `maxRounds` from them, `branch`… | `src/frontend/lib/factory-answers/answers.ts:442` |
| [`WaveParallelism`](#interface-WaveParallelism) | type | ×0 | ×0 | Sum of a wave's rows' known wallMs over its wall time; `coders*` from the table's flow. | `src/frontend/lib/factory-answers/answers.ts:1032` |
| [`WaveReason`](#interface-WaveReason) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:437` |
| [`WaveTaskState`](#interface-WaveTaskState) | type | ×0 | ×0 |  | `src/frontend/lib/factory-answers/answers.ts:705` |
| [`WaveTime`](#interface-WaveTime) | type | ×0 | ×0 | Wall time in ms. Parallel tasks sum, so the parts may exceed `total` (from its first `building` to its end or now). | `src/frontend/lib/factory-answers/answers.ts:610` |
| [`WaveUpdate`](#interface-WaveUpdate) | type | ×0 | ×0 | One `update` event as `waves.get` shows it: the task's `key` (null: the wave's own) and the fields it changed. | `src/frontend/lib/factory-answers/answers.ts:525` |
| [`WavesListPartsAnswer`](#interface-WavesListPartsAnswer) | type | ×0 | ×0 | The answer of `waves.list` with `parts`: `version` and the parts named, any other absent. | `src/frontend/lib/factory-answers/answers.ts:1452` |
| [`Window`](#interface-Window) | type | ×0 | ×0 | Which plans the per-task numbers span: `all` and `listed` every plan given (`listed`: a listing's window of `ms`),… | `src/frontend/lib/factory-answers/answers.ts:1464` |
| [`factoryIdFaults`](#interface-factoryIdFaults) | function | ×0 | ×0 | One fault per kind of factory ID or trailer `text` holds: a repository's history names none. | `src/frontend/lib/factory-answers/answers.ts:737-743` |
| [`titleLimitFaults`](#interface-titleLimitFaults) | function | ×0 | ×0 | The faults of length and characters, which a title of any form has to be free of. | `src/frontend/lib/factory-answers/answers.ts:746-751` |

<a id="interface-AgentType"></a>

**`AgentType`** · `src/frontend/lib/factory-answers/answers.ts:786` · type · ×11 files · ×25 uses

```ts
export type AgentType
```

<a id="interface-WorkGraph"></a>

**`WorkGraph`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×10 files · ×17 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](generated-answers.ts.md#interface-WorkGraph)

<a id="interface-BrainstormSettledPlan"></a>

**`BrainstormSettledPlan`** · `src/frontend/lib/factory-answers/answers.ts:1399-1410` · type · ×5 files · ×6 uses

```ts
export type BrainstormSettledPlan
```

An ended plan as its closed row shows it.

<a id="interface-WorkNode"></a>

**`WorkNode`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×5 files · ×46 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](generated-answers.ts.md#interface-WorkNode)

<a id="interface-Tier"></a>

**`Tier`** · `src/frontend/lib/factory-answers/answers.ts:206` · type · ×4 files · ×5 uses

```ts
export type Tier
```

<a id="interface-AgentRow"></a>

**`AgentRow`** · `src/frontend/lib/factory-answers/answers.ts:1357-1373` · interface · ×3 files · ×7 uses

```ts
export interface AgentRow extends AgentRun
```

One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it.

<a id="interface-BrainstormRecordName"></a>

**`BrainstormRecordName`** · `src/frontend/lib/factory-answers/answers.ts:713` · type · ×3 files · ×14 uses

```ts
export type BrainstormRecordName
```

<a id="interface-ConfigForm"></a>

**`ConfigForm`** · `src/frontend/lib/factory-answers/answers.ts:1723-1741` · interface · ×3 files · ×5 uses

```ts
export interface ConfigForm
```

<a id="interface-FormChange"></a>

**`FormChange`** · `src/frontend/lib/factory-answers/answers.ts:1717-1721` · interface · ×3 files · ×2 uses

```ts
export interface FormChange
```

One changed value: `yaml` is a section's text, `value` any other; neither or null takes the key out of the file.

<a id="interface-MapAgentView"></a>

**`MapAgentView`** · `src/frontend/lib/factory-answers/answers.ts:1677-1685` · interface · ×3 files · ×7 uses

```ts
export interface MapAgentView
```

`note` only when the map cannot be read: then `parts` is empty.

<a id="interface-MapViewRole"></a>

**`MapViewRole`** · `src/frontend/lib/factory-answers/answers.ts:1671` · type · ×3 files · ×9 uses

```ts
export type MapViewRole
```

<a id="interface-OrchestratorView"></a>

**`OrchestratorView`** · `src/frontend/lib/factory-answers/answers.ts:1378-1395` · interface · ×3 files · ×3 uses

```ts
export interface OrchestratorView
```

A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of
writing. `context`: the tokens its session holds now.

<a id="interface-SessionLanding"></a>

**`SessionLanding`** · `src/frontend/lib/factory-answers/answers.ts:1692` · type · ×3 files · ×4 uses

```ts
export type SessionLanding
```

One merge a session brought about, of `repos.landings`.
- `at`: ISO time of the merge; `text`: its changelog entry in Markdown
- `wave`: null for work of the session itself

<a id="interface-ShownField"></a>

**`ShownField`** · `src/frontend/lib/factory-answers/answers.ts:1714` · type · ×3 files · ×7 uses

```ts
export type ShownField
```

One field: where it stands in the file, how it is shown and what holds while it is not set (null: nothing).

<a id="interface-WavesListPart"></a>

**`WavesListPart`** · `src/frontend/lib/factory-answers/answers.ts:1446` · type · ×3 files · ×5 uses

```ts
export type WavesListPart
```

<a id="interface-BrainstormAnswer"></a>

**`BrainstormAnswer`** · `src/frontend/lib/factory-answers/answers.ts:1397` · type · ×2 files · ×3 uses

```ts
export type BrainstormAnswer
```

The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs, its relation graph and the work of its plans.

<a id="interface-BrainstormDetails"></a>

**`BrainstormDetails`** · `src/frontend/lib/factory-answers/answers.ts:1420-1424` · type · ×2 files · ×2 uses

```ts
export type BrainstormDetails
```

The answer of `brainstorm.details`; an id asked for that is unknown, or no ended plan, is left out.

<a id="interface-BrainstormItem"></a>

**`BrainstormItem`** · `src/frontend/lib/factory-answers/answers.ts:21` · type · ×2 files · ×2 uses

```ts
export type BrainstormItem
```

A brainstorm record's item as memory-store stores it: its record's fields beside these.

<a id="interface-COMMIT_TITLE_RE"></a>

**`COMMIT_TITLE_RE`** · `src/frontend/lib/factory-answers/answers.ts:718` · constant · ×2 files · ×2 uses

```ts
export const COMMIT_TITLE_RE
```

A conventional commit subject: the form the title of a task or wave must have.

<a id="interface-CONTEXT_PART_KINDS"></a>

**`CONTEXT_PART_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:981` · constant · ×2 files · ×3 uses

```ts
export const CONTEXT_PART_KINDS
```

Every kind of part in an agent's first context.

<a id="interface-FiveNumbers"></a>

**`FiveNumbers`** · `src/frontend/lib/factory-answers/answers.ts:946` · type · ×2 files · ×2 uses

```ts
export type FiveNumbers
```

Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default).

<a id="interface-GraphCommit"></a>

**`GraphCommit`** · `src/frontend/lib/factory-answers/answers.ts:768` · type · ×2 files · ×3 uses

```ts
export type GraphCommit
```

A merged task's commit: git's short hash and its subject line.

<a id="interface-GraphTokens"></a>

**`GraphTokens`** · `src/frontend/lib/factory-answers/answers.ts:764` · type · ×2 files · ×2 uses

```ts
export type GraphTokens
```

`input` the uncached input: the four never overlap.

<a id="interface-HandOverCounts"></a>

**`HandOverCounts`** · `src/frontend/lib/factory-answers/answers.ts:967-979` · type · ×2 files · ×4 uses

```ts
export type HandOverCounts
```

The hand-overs of one role on one path (contract hand-over-figures); null: the stored data cannot tell.

<a id="interface-InsightSummary"></a>

**`InsightSummary`** · `src/frontend/lib/factory-answers/answers.ts:1216-1231` · type · ×2 files · ×4 uses

```ts
export type InsightSummary
```

What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`.

<a id="interface-Insights"></a>

**`Insights`** · `src/frontend/lib/factory-answers/answers.ts:1304-1349` · interface · ×2 files · ×2 uses

```ts
export interface Insights
```

The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave, `trend` only for all.

<a id="interface-MapViewPart"></a>

**`MapViewPart`** · `src/frontend/lib/factory-answers/answers.ts:1675` · type · ×2 files · ×5 uses

```ts
export type MapViewPart
```

One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always part.

<a id="interface-PlanAnswer"></a>

**`PlanAnswer`** · `src/frontend/lib/factory-answers/answers.ts:708` · type · ×2 files · ×3 uses

```ts
export type PlanAnswer
```

The answer of `plans.get`. `standing`: where the whole plan stands over all its repositories, as its node in `BrainstormAnswer.work` says; `stage` is this store's alone.

<a id="interface-RUNTIME_PARTS"></a>

**`RUNTIME_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:1005` · constant · ×2 files · ×2 uses

```ts
export const RUNTIME_PARTS
```

A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`.

<a id="interface-RoleContext"></a>

**`RoleContext`** · `src/frontend/lib/factory-answers/answers.ts:997-1002` · type · ×2 files · ×4 uses

```ts
export type RoleContext
```

Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no launch recorded in scope.

<a id="interface-RoleInsight"></a>

**`RoleInsight`** · `src/frontend/lib/factory-answers/answers.ts:952-965` · interface · ×2 files · ×3 uses

```ts
export interface RoleInsight
```

One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a separate total.

<a id="interface-RoleSum"></a>

**`RoleSum`** · `src/frontend/lib/factory-answers/answers.ts:892-897` · interface · ×2 files · ×3 uses

```ts
export interface RoleSum
```

Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and `cost` as `sumKnown`.

<a id="interface-RuntimeBreakdown"></a>

**`RuntimeBreakdown`** · `src/frontend/lib/factory-answers/answers.ts:1009-1015` · type · ×2 files · ×4 uses

```ts
export type RuntimeBreakdown
```

<a id="interface-SpecificationOutcome"></a>

**`SpecificationOutcome`** · `src/frontend/lib/factory-answers/answers.ts:1059-1065` · type · ×2 files · ×5 uses

```ts
export type SpecificationOutcome
```

A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null while a wave runs.

<a id="interface-TIERS"></a>

**`TIERS`** · `src/frontend/lib/factory-answers/answers.ts:205` · constant · ×2 files · ×2 uses

```ts
export const TIERS
```

The model tiers a project names, the least capable first; `roles` say which role runs on which. `cheap` is no agent's: gigachad runs small one-shot chores on it.

<a id="interface-TimelineKind"></a>

**`TimelineKind`** · `src/frontend/lib/factory-answers/answers.ts:189` · type · ×2 files · ×3 uses

```ts
export type TimelineKind
```

<a id="interface-Usage"></a>

**`Usage`** · `src/frontend/lib/factory-answers/answers.ts:219` · type · ×2 files · ×2 uses

```ts
export type Usage
```

Tokens and cost (dollars) of model calls; `input` is uncached input tokens.

<a id="interface-WaveReview"></a>

**`WaveReview`** · `src/frontend/lib/factory-answers/answers.ts:495-513` · type · ×2 files · ×4 uses

```ts
export type WaveReview
```

<a id="interface-WaveView"></a>

**`WaveView`** · `src/frontend/lib/factory-answers/answers.ts:551-608` · interface · ×2 files · ×3 uses

```ts
export interface WaveView extends Omit<WaveDeclaration, "overrides" | "after" | "isQueued" | "base" | "contracts">
```

A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks.

<a id="interface-WavesListAnswer"></a>

**`WavesListAnswer`** · `src/frontend/lib/factory-answers/answers.ts:1433` · type · ×2 files · ×2 uses

```ts
export type WavesListAnswer
```

The answer of `waves.list`.
- `brainstormRef`: the brainstorm of the session `origin`; null without a brainstorm session's `origin`
- `brainstorm`: what `brainstormRef` names, in full; null with it, and in a `brief` answer
- `workspaces`: the open workspaces of the listing's repository, every open one without a repository
- `unknown`: each agent whose usage is unknown, each ended wave whose record could not be computed and each wave this
  release cannot read, which the answer leaves out; empty when all is known

<a id="interface-WorkKind"></a>

**`WorkKind`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](generated-answers.ts.md#interface-WorkKind)

<a id="interface-commitTitleFaults"></a>

**`commitTitleFaults`** · `src/frontend/lib/factory-answers/answers.ts:754-758` · function · ×2 files · ×2 uses

```ts
export function commitTitleFaults(title: string): string[]
```

Every fault of a commit title, [] for none.

<a id="interface-AgentLaunch"></a>

**`AgentLaunch`** · `src/frontend/lib/factory-answers/answers.ts:43-49` · interface · ×1 files · ×1 uses

```ts
export interface AgentLaunch
```

One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed.

<a id="interface-AnsweredFinding"></a>

**`AnsweredFinding`** · `src/frontend/lib/factory-answers/answers.ts:53-60` · interface · ×1 files · ×2 uses

```ts
export interface AnsweredFinding extends FindingDetail
```

A finding of a task's or wave's review as published.

<a id="interface-ArchitectView"></a>

**`ArchitectView`** · `src/frontend/lib/factory-answers/answers.ts:663-673` · interface · ×1 files · ×1 uses

```ts
export interface ArchitectView
```

The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file;
`time` (ms) null: an interrupted turn has none to end at.

<a id="interface-BrainstormLog"></a>

**`BrainstormLog`** · `src/frontend/lib/factory-answers/answers.ts:759` · type · ×1 files · ×1 uses

```ts
export type BrainstormLog
```

<a id="interface-BrainstormPlanPart"></a>

**`BrainstormPlanPart`** · `src/frontend/lib/factory-answers/answers.ts:1418` · type · ×1 files · ×1 uses

```ts
export type BrainstormPlanPart
```

What hangs under one ended plan: its waves, tasks, agents, points and feedback, each list in the order of the whole answer.

<a id="interface-BrainstormSlimAnswer"></a>

**`BrainstormSlimAnswer`** · `src/frontend/lib/factory-answers/answers.ts:1416` · type · ×1 files · ×1 uses

```ts
export type BrainstormSlimAnswer
```

The answer of `brainstorm.get` with `foldEnded`: without what hangs under ended plans (`BrainstormPlanPart`), which `brainstorm.details` answers.
- `settledPlans`: every ended plan by its record's id
- `work` keeps a wave or task of an ended plan that a node outside the plan's part names in `after`, with its wave: the part holds it too

<a id="interface-ComparedGroup"></a>

**`ComparedGroup`** · `src/frontend/lib/factory-answers/answers.ts:1263-1276` · type · ×1 files · ×1 uses

```ts
export type ComparedGroup
```

The figures of the waves whose coders ran on `coderModels`; null: all waves of the side.

<a id="interface-ContextPartKind"></a>

**`ContextPartKind`** · `src/frontend/lib/factory-answers/answers.ts:982` · type · ×1 files · ×1 uses

```ts
export type ContextPartKind
```

<a id="interface-ErrorLog"></a>

**`ErrorLog`** · `src/frontend/lib/factory-answers/answers.ts:1051-1056` · type · ×1 files · ×3 uses

```ts
export type ErrorLog
```

Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider` them per provider ("unknown" for null).

<a id="interface-FiguresExport"></a>

**`FiguresExport`** · `src/frontend/lib/factory-answers/answers.ts:1470-1482` · type · ×1 files · ×1 uses

```ts
export type FiguresExport
```

<a id="interface-GATE_KINDS"></a>

**`GATE_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:984` · constant · ×1 files · ×1 uses

```ts
export const GATE_KINDS
```

`merge_batch`: one run for several merges of the queue, recorded for the merge that ran it.

<a id="interface-GateKind"></a>

**`GateKind`** · `src/frontend/lib/factory-answers/answers.ts:985` · type · ×1 files · ×1 uses

```ts
export type GateKind
```

<a id="interface-GateTime"></a>

**`GateTime`** · `src/frontend/lib/factory-answers/answers.ts:1008` · type · ×1 files · ×1 uses

```ts
export type GateTime
```

Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those killed or on a broken environment.

<a id="interface-GraphNode"></a>

**`GraphNode`** · `src/frontend/lib/factory-answers/answers.ts:781` · type · ×1 files · ×1 uses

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

**`GraphNodeKind`** · `src/frontend/lib/factory-answers/answers.ts:761` · type · ×1 files · ×2 uses

```ts
export type GraphNodeKind
```

<a id="interface-GraphSpan"></a>

**`GraphSpan`** · `src/frontend/lib/factory-answers/answers.ts:766` · type · ×1 files · ×2 uses

```ts
export type GraphSpan
```

ISO times; `end` null while it runs or does not rest, never earlier than `start`.

<a id="interface-InsightFinding"></a>

**`InsightFinding`** · `src/frontend/lib/factory-answers/answers.ts:1212` · type · ×1 files · ×2 uses

```ts
export type InsightFinding
```

One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline; `note`: within the recent waves.

<a id="interface-InsightLane"></a>

**`InsightLane`** · `src/frontend/lib/factory-answers/answers.ts:1067` · type · ×1 files · ×6 uses

```ts
export type InsightLane
```

One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown.

<a id="interface-InsightOutlier"></a>

**`InsightOutlier`** · `src/frontend/lib/factory-answers/answers.ts:950` · type · ×1 files · ×4 uses

```ts
export type InsightOutlier
```

An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `<type>:<id>` handle. Never on cost.

<a id="interface-MODEL_ROLES"></a>

**`MODEL_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:207` · constant · ×1 files · ×1 uses

```ts
export const MODEL_ROLES
```

<a id="interface-MachineInsight"></a>

**`MachineInsight`** · `src/frontend/lib/factory-answers/answers.ts:1156-1172` · type · ×1 files · ×1 uses

```ts
export type MachineInsight
```

<a id="interface-MachineUsage"></a>

**`MachineUsage`** · `src/frontend/lib/factory-answers/answers.ts:1073-1080` · type · ×1 files · ×1 uses

```ts
export type MachineUsage
```

Every figure is null when it could not be measured.

<a id="interface-OrchestrationOverhead"></a>

**`OrchestrationOverhead`** · `src/frontend/lib/factory-answers/answers.ts:1026-1029` · type · ×1 files · ×2 uses

```ts
export type OrchestrationOverhead
```

Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to its first task's start.

<a id="interface-PROVIDER_EVENT_KINDS"></a>

**`PROVIDER_EVENT_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:986` · constant · ×1 files · ×1 uses

```ts
export const PROVIDER_EVENT_KINDS
```

<a id="interface-ParallelismInsight"></a>

**`ParallelismInsight`** · `src/frontend/lib/factory-answers/answers.ts:1033` · type · ×1 files · ×2 uses

```ts
export type ParallelismInsight
```

<a id="interface-PlanStageFields"></a>

**`PlanStageFields`** · `src/frontend/lib/factory-answers/answers.ts:702` · type · ×1 files · ×1 uses

```ts
export type PlanStageFields
```

What a plan's answers carry of its state besides the waves.

<a id="interface-PlanView"></a>

**`PlanView`** · `src/frontend/lib/factory-answers/answers.ts:651-658` · interface · ×1 files · ×1 uses

```ts
export interface PlanView
```

A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.
`usage`: `runsUsage` of its agents, cost in dollars; null: none known.

<a id="interface-Promotion"></a>

**`Promotion`** · `src/frontend/lib/factory-answers/answers.ts:401-414` · interface · ×1 files · ×1 uses

```ts
export interface Promotion
```

A promotion of the release to its repository's master head (`release.promote`).

<a id="interface-ProviderEventKind"></a>

**`ProviderEventKind`** · `src/frontend/lib/factory-answers/answers.ts:987` · type · ×1 files · ×1 uses

```ts
export type ProviderEventKind
```

<a id="interface-RATE_LIMIT_WAIT_REASON"></a>

**`RATE_LIMIT_WAIT_REASON`** · `src/frontend/lib/factory-answers/answers.ts:167` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_WAIT_REASON
```

Starts the reason of a `running` task whose coder waits for the provider's rate limit; the time it goes on follows.

<a id="interface-ReleaseStatus"></a>

**`ReleaseStatus`** · `src/frontend/lib/factory-answers/answers.ts:416-432` · interface · ×1 files · ×1 uses

```ts
export interface ReleaseStatus
```

`release.status`.

<a id="interface-ResolvedSettings"></a>

**`ResolvedSettings`** · `src/frontend/lib/factory-answers/answers.ts:215` · type · ×1 files · ×1 uses

```ts
export type ResolvedSettings
```

A repository's stored settings over the factory's defaults.

<a id="interface-ReviewFindingsExport"></a>

**`ReviewFindingsExport`** · `src/frontend/lib/factory-answers/answers.ts:1592-1598` · type · ×1 files · ×1 uses

```ts
export type ReviewFindingsExport
```

<a id="interface-ReviewTextsExport"></a>

**`ReviewTextsExport`** · `src/frontend/lib/factory-answers/answers.ts:1622-1628` · type · ×1 files · ×1 uses

```ts
export type ReviewTextsExport
```

<a id="interface-RoleWaiting"></a>

**`RoleWaiting`** · `src/frontend/lib/factory-answers/answers.ts:1041` · type · ×1 files · ×3 uses

```ts
export type RoleWaiting
```

waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first.

<a id="interface-Roles"></a>

**`Roles`** · `src/frontend/lib/factory-answers/answers.ts:210` · type · ×1 files · ×1 uses

```ts
export type Roles
```

<a id="interface-RoundTrigger"></a>

**`RoundTrigger`** · `src/frontend/lib/factory-answers/answers.ts:790` · type · ×1 files · ×1 uses

```ts
export type RoundTrigger
```

<a id="interface-ScoutAnswer"></a>

**`ScoutAnswer`** · `src/frontend/lib/factory-answers/answers.ts:300` · type · ×1 files · ×2 uses

```ts
export type ScoutAnswer
```

The answer of `scouts.get`.

<a id="interface-ScoutView"></a>

**`ScoutView`** · `src/frontend/lib/factory-answers/answers.ts:263-298` · interface · ×1 files · ×1 uses

```ts
export interface ScoutView
```

A scout as clients see it. `running`: its runner lives. `interrupted`: not final, its runner gone.

<a id="interface-SessionFigures"></a>

**`SessionFigures`** · `src/frontend/lib/factory-answers/answers.ts:799-820` · interface · ×1 files · ×1 uses

```ts
export interface SessionFigures
```

What an agent's session files give, summed over its sessions.

<a id="interface-Settings"></a>

**`Settings`** · `src/frontend/lib/factory-answers/answers.ts:31-41` · interface · ×1 files · ×1 uses

```ts
export interface Settings
```

<a id="interface-SettingsSource"></a>

**`SettingsSource`** · `src/frontend/lib/factory-answers/answers.ts:217` · type · ×1 files · ×1 uses

```ts
export type SettingsSource
```

Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch.

<a id="interface-Spread"></a>

**`Spread`** · `src/frontend/lib/factory-answers/answers.ts:1118` · type · ×1 files · ×1 uses

```ts
export type Spread
```

Median and 95th percentile of the known values (linear interpolation, as `FiveNumbers`); null without one.

<a id="interface-StandstillFigure"></a>

**`StandstillFigure`** · `src/frontend/lib/factory-answers/answers.ts:1287-1294` · type · ×1 files · ×5 uses

```ts
export type StandstillFigure
```

The standstills of a plan ("" without one) by one cause that began in one week; `ms`: summed.

<a id="interface-StandstillInsight"></a>

**`StandstillInsight`** · `src/frontend/lib/factory-answers/answers.ts:1296-1302` · type · ×1 files · ×1 uses

```ts
export type StandstillInsight
```

How often and how long waves stood still: stretches of at least 5 minutes in which nothing of a wave ran, nobody was asked and it waited for no other wave.

<a id="interface-State"></a>

**`State`** · `src/frontend/lib/factory-answers/answers.ts:30` · type · ×1 files · ×1 uses

```ts
export type State
```

`waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
verdict comes as `/factory reviewed`.

<a id="interface-StoredSettings"></a>

**`StoredSettings`** · `src/frontend/lib/factory-answers/answers.ts:212` · type · ×1 files · ×1 uses

```ts
export type StoredSettings
```

Settings as stored or given: every key optional.

<a id="interface-SummaryWave"></a>

**`SummaryWave`** · `src/frontend/lib/factory-answers/answers.ts:1210` · type · ×1 files · ×1 uses

```ts
export type SummaryWave
```

A wave a finding or the costliest list names; `figure`: its own figure in words.

<a id="interface-TASK_ROLES"></a>

**`TASK_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:202` · constant · ×1 files · ×1 uses

```ts
export const TASK_ROLES
```

Which system prompt a task's agent starts with; absent: coder.

<a id="interface-TaskActionName"></a>

**`TaskActionName`** · `src/frontend/lib/factory-answers/answers.ts:311` · type · ×1 files · ×1 uses

```ts
export type TaskActionName
```

<a id="interface-TaskListRow"></a>

**`TaskListRow`** · `src/frontend/lib/factory-answers/answers.ts:393-396` · type · ×1 files · ×1 uses

```ts
export type TaskListRow
```

A task as a row of `tasks.list` with `rows`: the fields a list shows, each equal to the same field of `ListedTask`.

<a id="interface-TaskRole"></a>

**`TaskRole`** · `src/frontend/lib/factory-answers/answers.ts:203` · type · ×1 files · ×2 uses

```ts
export type TaskRole
```

<a id="interface-TaskTime"></a>

**`TaskTime`** · `src/frontend/lib/factory-answers/answers.ts:1191-1208` · type · ×1 files · ×1 uses

```ts
export type TaskTime
```

Where a task's time went, ms, each null when its source recorded nothing; the parts need not sum to its duration.

<a id="interface-TaskView"></a>

**`TaskView`** · `src/frontend/lib/factory-answers/answers.ts:313-389` · interface · ×1 files · ×1 uses

```ts
export interface TaskView
```

A task as every client sees it. `running`: a live runner holds the task, or its launch is under way.

<a id="interface-TimelineData"></a>

**`TimelineData`** · `src/frontend/lib/factory-answers/answers.ts:178-188` · interface · ×1 files · ×1 uses

```ts
export interface TimelineData
```

`coder` and `user`: the text of a message; the others carry the `factory-*` entry's data unchanged.

<a id="interface-TimelineEntry"></a>

**`TimelineEntry`** · `src/frontend/lib/factory-answers/answers.ts:191` · type · ×1 files · ×1 uses

```ts
export type TimelineEntry
```

One entry of `tasks.timeline`, discriminated on `kind`.

<a id="interface-ToolFailures"></a>

**`ToolFailures`** · `src/frontend/lib/factory-answers/answers.ts:1036` · type · ×1 files · ×2 uses

```ts
export type ToolFailures
```

Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures.

<a id="interface-ToolInputShare"></a>

**`ToolInputShare`** · `src/frontend/lib/factory-answers/answers.ts:1023` · type · ×1 files · ×2 uses

```ts
export type ToolInputShare
```

Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first.

<a id="interface-TypeTotal"></a>

**`TypeTotal`** · `src/frontend/lib/factory-answers/answers.ts:1462` · type · ×1 files · ×1 uses

```ts
export type TypeTotal
```

<a id="interface-UiCheck"></a>

**`UiCheck`** · `src/frontend/lib/factory-answers/answers.ts:64-72` · interface · ×1 files · ×1 uses

```ts
export interface UiCheck
```

One check a reviewer ran (or could not run) in the task's running preview; it never rejects on its own.

<a id="interface-Unknown"></a>

**`Unknown`** · `src/frontend/lib/factory-answers/answers.ts:1351-1355` · interface · ×1 files · ×1 uses

```ts
export interface Unknown
```

Data a derivation could not know; `why`: one line.

<a id="interface-UsageSum"></a>

**`UsageSum`** · `src/frontend/lib/factory-answers/answers.ts:1139` · type · ×1 files · ×1 uses

```ts
export type UsageSum
```

`MachineUsage` of several launches or commands: CPU fields summed over the known, peaks the highest known, each null when none is known.

<a id="interface-WAVES_LIST_FULL_PARTS"></a>

**`WAVES_LIST_FULL_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:1448` · constant · ×1 files · ×1 uses

```ts
export const WAVES_LIST_FULL_PARTS
```

The parts of the full answer, which a call without `parts` gets.

<a id="interface-WaveComparison"></a>

**`WaveComparison`** · `src/frontend/lib/factory-answers/answers.ts:1278-1285` · type · ×1 files · ×1 uses

```ts
export type WaveComparison
```

The merged waves before and after a time or a release; each side holds the group of all its waves first, then one per set of coder models.

<a id="interface-WaveListRow"></a>

**`WaveListRow`** · `src/frontend/lib/factory-answers/answers.ts:1435-1440` · type · ×1 files · ×1 uses

```ts
export type WaveListRow
```

A wave as one line of a listing: the fields of its `WaveView` that need no text of its work. The optional ones are absent in the answer of a release before them.

<a id="interface-WaveMeasures"></a>

**`WaveMeasures`** · `src/frontend/lib/factory-answers/answers.ts:1233-1261` · type · ×1 files · ×1 uses

```ts
export type WaveMeasures
```

What one wave took and cost, apart from its waiting for earlier waves (contract insights-comparison).

<a id="interface-WaveStage"></a>

**`WaveStage`** · `src/frontend/lib/factory-answers/answers.ts:436` · type · ×1 files · ×1 uses

```ts
export type WaveStage
```

<a id="interface-WaveState"></a>

**`WaveState`** · `src/frontend/lib/factory-answers/answers.ts:706` · type · ×1 files · ×1 uses

```ts
export type WaveState
```

<a id="interface-WaveTable"></a>

**`WaveTable`** · `src/frontend/lib/factory-answers/answers.ts:907-919` · interface · ×1 files · ×3 uses

```ts
export interface WaveTable
```

<a id="interface-WaveTableRow"></a>

**`WaveTableRow`** · `src/frontend/lib/factory-answers/answers.ts:870-890` · interface · ×1 files · ×5 uses

```ts
export interface WaveTableRow
```

One agent of a wave.

<a id="interface-WavesListParts"></a>

**`WavesListParts`** · `src/frontend/lib/factory-answers/answers.ts:1445` · type · ×1 files · ×1 uses

```ts
export type WavesListParts
```

Every part a `waves.list` call can name in `parts`: those of the full answer and three short ones.
- `waveRows`: `waves` as rows; `activeAgents`: the active ones of `agents.rows`; `cost`: the cost of the session's runs in dollars, unrounded, null while none is known

<a id="interface-WorkAction"></a>

**`WorkAction`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](generated-answers.ts.md#interface-WorkAction)

<a id="interface-WorkLink"></a>

**`WorkLink`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](generated-answers.ts.md#interface-WorkLink)

<a id="interface-WorkState"></a>

**`WorkState`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×6 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](generated-answers.ts.md#interface-WorkState)

<a id="interface-WorkspaceView"></a>

**`WorkspaceView`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](generated-answers.ts.md#interface-WorkspaceView)

<a id="interface-WorkspacesListAnswer"></a>

**`WorkspacesListAnswer`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](generated-answers.ts.md#interface-WorkspacesListAnswer)

<a id="interface-ANSWER_VERSIONS"></a>

**`ANSWER_VERSIONS`** · `src/frontend/lib/factory-answers/answers.ts:19` · constant · ×0 files · ×0 uses

```ts
export const ANSWER_VERSIONS
```

The current version of each published answer; a break of `brainstorm.get` raises `waves.list` too, which nests it.

<a id="interface-AgentCaller"></a>

**`AgentCaller`** · `src/frontend/lib/factory-answers/answers.ts:261` · type · ×0 files · ×0 uses

```ts
export type AgentCaller
```

Who started an agent. `id`: the task's, the wave's, the session's, the plan's store, the workspace's or, for `planner`, a former role in stored records only, its repository's primary checkout (null for a caller without one: the CLI).

<a id="interface-AgentRun"></a>

**`AgentRun`** · `src/frontend/lib/factory-answers/answers.ts:921-942` · interface · ×0 files · ×0 uses

```ts
export interface AgentRun
```

One agent, wherever it ran (contract `metrics`).

<a id="interface-AgentTable"></a>

**`AgentTable`** · `src/frontend/lib/factory-answers/answers.ts:1453-1461` · interface · ×0 files · ×0 uses

```ts
export interface AgentTable
```

<a id="interface-ArchitectTurnView"></a>

**`ArchitectTurnView`** · `src/frontend/lib/factory-answers/answers.ts:678-687` · type · ×0 files · ×0 uses

```ts
export type ArchitectTurnView
```

What a done turn handed over, else empty lists: `specifications`: the contracts per specification; `proposals`: what the
architect may not do itself; `goalConflicts`: goals that contradict each other, by their ids, for the owner.

<a id="interface-BRAINSTORM_RECORDS"></a>

**`BRAINSTORM_RECORDS`** · `src/frontend/lib/factory-answers/answers.ts:712` · constant · ×0 files · ×0 uses

```ts
export const BRAINSTORM_RECORDS
```

<a id="interface-BrainstormGraph"></a>

**`BrainstormGraph`** · `src/frontend/lib/factory-answers/answers.ts:782` · type · ×0 files · ×0 uses

```ts
export type BrainstormGraph
```

<a id="interface-BrainstormLook"></a>

**`BrainstormLook`** · `src/frontend/lib/factory-answers/answers.ts:760` · type · ×0 files · ×0 uses

```ts
export type BrainstormLook
```

<a id="interface-CONTROL_CHAR_RE"></a>

**`CONTROL_CHAR_RE`** · `src/frontend/lib/factory-answers/answers.ts:721` · constant · ×0 files · ×0 uses

```ts
export const CONTROL_CHAR_RE
```

Control characters but the newline (tab included); a NUL cannot even pass as an argument.

<a id="interface-CoderFigures"></a>

**`CoderFigures`** · `src/frontend/lib/factory-answers/answers.ts:821-832` · interface · ×0 files · ×0 uses

```ts
export interface CoderFigures
```

<a id="interface-CoderTime"></a>

**`CoderTime`** · `src/frontend/lib/factory-answers/answers.ts:834-845` · interface · ×0 files · ×0 uses

```ts
export interface CoderTime
```

Where a coder's or documenter's time went by its session, kept with the wave because session files do not outlive it.

<a id="interface-CommandFact"></a>

**`CommandFact`** · `src/frontend/lib/factory-answers/answers.ts:1088-1103` · type · ×0 files · ×0 uses

```ts
export type CommandFact
```

One measured command.

<a id="interface-CommandInsight"></a>

**`CommandInsight`** · `src/frontend/lib/factory-answers/answers.ts:1120-1137` · type · ×0 files · ×0 uses

```ts
export type CommandInsight
```

The runs of one command on one machine in the window. A sum is over the runs whose figure is known and null when none is; a peak is the highest known.

<a id="interface-CommandUse"></a>

**`CommandUse`** · `src/frontend/lib/factory-answers/answers.ts:1084` · type · ×0 files · ×0 uses

```ts
export type CommandUse
```

What a heavy command is.

<a id="interface-CoreBooking"></a>

**`CoreBooking`** · `src/frontend/lib/factory-answers/answers.ts:1086` · type · ×0 files · ×0 uses

```ts
export type CoreBooking
```

The wait for cores before a command.

<a id="interface-DecisionAsk"></a>

**`DecisionAsk`** · `src/frontend/lib/factory-answers/answers.ts:306` · type · ×0 files · ×0 uses

```ts
export type DecisionAsk
```

The structured fields of an ask to the supervisor. `default`: the label of the option taken when nobody answers.

<a id="interface-DecisionOption"></a>

**`DecisionOption`** · `src/frontend/lib/factory-answers/answers.ts:304` · type · ×0 files · ×0 uses

```ts
export type DecisionOption
```

One way to decide an ask; exactly one option of an ask is `recommended: true`.

<a id="interface-ErrorRow"></a>

**`ErrorRow`** · `src/frontend/lib/factory-answers/answers.ts:1049` · type · ×0 files · ×0 uses

```ts
export type ErrorRow
```

<a id="interface-ExplainerState"></a>

**`ExplainerState`** · `src/frontend/lib/factory-answers/answers.ts:1652-1665` · interface · ×0 files · ×0 uses

```ts
export interface ExplainerState
```

What the explainer of one repository's findings does (`explainers.wake`, `explainers.cleanUp`, `explainers.get`).

<a id="interface-FEEDBACK_KINDS"></a>

**`FEEDBACK_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:249` · constant · ×0 files · ×0 uses

```ts
export const FEEDBACK_KINDS
```

<a id="interface-FINAL_SCOUT_STATES"></a>

**`FINAL_SCOUT_STATES`** · `src/frontend/lib/factory-answers/answers.ts:259` · constant · ×0 files · ×0 uses

```ts
export const FINAL_SCOUT_STATES: readonly ScoutState[]
```

<a id="interface-FiguresAgentRow"></a>

**`FiguresAgentRow`** · `src/frontend/lib/factory-answers/answers.ts:1512-1524` · type · ×0 files · ×0 uses

```ts
export type FiguresAgentRow
```

<a id="interface-FiguresFlow"></a>

**`FiguresFlow`** · `src/frontend/lib/factory-answers/answers.ts:1485-1487` · type · ×0 files · ×0 uses

```ts
export type FiguresFlow
```

<a id="interface-FiguresGateRow"></a>

**`FiguresGateRow`** · `src/frontend/lib/factory-answers/answers.ts:1546-1564` · type · ×0 files · ×0 uses

```ts
export type FiguresGateRow
```

<a id="interface-FiguresMessageRow"></a>

**`FiguresMessageRow`** · `src/frontend/lib/factory-answers/answers.ts:1567-1587` · type · ×0 files · ×0 uses

```ts
export type FiguresMessageRow
```

A message between agents of the factory's pools, a `returned` notice included.

<a id="interface-FiguresReviewRow"></a>

**`FiguresReviewRow`** · `src/frontend/lib/factory-answers/answers.ts:1525-1543` · type · ×0 files · ×0 uses

```ts
export type FiguresReviewRow
```

<a id="interface-FiguresTaskRow"></a>

**`FiguresTaskRow`** · `src/frontend/lib/factory-answers/answers.ts:1503-1511` · type · ×0 files · ×0 uses

```ts
export type FiguresTaskRow
```

A task that left `pending`; merged is state "done".

<a id="interface-FiguresWaveRow"></a>

**`FiguresWaveRow`** · `src/frontend/lib/factory-answers/answers.ts:1488-1501` · type · ×0 files · ×0 uses

```ts
export type FiguresWaveRow
```

<a id="interface-FiguresWorkspaceReviewRow"></a>

**`FiguresWorkspaceReviewRow`** · `src/frontend/lib/factory-answers/answers.ts:1545` · type · ×0 files · ×0 uses

```ts
export type FiguresWorkspaceReviewRow
```

A workspace's review; `id` and `session` are the reviewer's session.

<a id="interface-FolderWaits"></a>

**`FolderWaits`** · `src/frontend/lib/factory-answers/answers.ts:1047` · type · ×0 files · ×0 uses

```ts
export type FolderWaits
```

Per role with a `slot_wait` span in scope: how long its launches waited for their folder. `peakInUse` and `cap`: the
most reading folders in use when one of them got its folder, and the latest cap; null for a role that waits for a
pi-slot (coders).

<a id="interface-FormControl"></a>

**`FormControl`** · `src/frontend/lib/factory-answers/answers.ts:1695` · type · ×0 files · ×0 uses

```ts
export type FormControl
```

`yaml`: a section without a sensible field, edited as YAML text. `commands`: argv lists, `words`: one argv or a list of strings.

<a id="interface-FormField"></a>

**`FormField`** · `src/frontend/lib/factory-answers/answers.ts:1699-1708` · interface · ×0 files · ×0 uses

```ts
export interface FormField
```

How a value of `factory.yaml` is shown in the setup form; every row of the factory's tables of keys and settings has to say it.

<a id="interface-FormFields"></a>

**`FormFields`** · `src/frontend/lib/factory-answers/answers.ts:1711` · type · ×0 files · ×0 uses

```ts
export type FormFields
```

The fields of one key by their path below it, `""` being the key itself.

<a id="interface-FormGroup"></a>

**`FormGroup`** · `src/frontend/lib/factory-answers/answers.ts:1696` · type · ×0 files · ×0 uses

```ts
export type FormGroup
```

<a id="interface-GateData"></a>

**`GateData`** · `src/frontend/lib/factory-answers/answers.ts:143` · type · ×0 files · ×0 uses

```ts
export type GateData
```

A gate step of a round (`gates`), a merge (`merge_gates`) or an `after_merge` hook, as the session stores it.

<a id="interface-GatePhase"></a>

**`GatePhase`** · `src/frontend/lib/factory-answers/answers.ts:116` · type · ×0 files · ×0 uses

```ts
export type GatePhase
```

<a id="interface-GateStep"></a>

**`GateStep`** · `src/frontend/lib/factory-answers/answers.ts:103-115` · interface · ×0 files · ×0 uses

```ts
export interface GateStep
```

<a id="interface-GraphAgent"></a>

**`GraphAgent`** · `src/frontend/lib/factory-answers/answers.ts:770` · type · ×0 files · ×0 uses

```ts
export type GraphAgent
```

An agent node's launch (null while none is recorded), first-request cache share and its `contexts.get` handle.

<a id="interface-GraphStatus"></a>

**`GraphStatus`** · `src/frontend/lib/factory-answers/answers.ts:762` · type · ×0 files · ×0 uses

```ts
export type GraphStatus
```

<a id="interface-InputTokens"></a>

**`InputTokens`** · `src/frontend/lib/factory-answers/answers.ts:795` · type · ×0 files · ×0 uses

```ts
export type InputTokens
```

Input tokens by kind, as reported; `uncached` is `Usage.input`.

<a id="interface-InsightDay"></a>

**`InsightDay`** · `src/frontend/lib/factory-answers/answers.ts:1214` · type · ×0 files · ×0 uses

```ts
export type InsightDay
```

The waves begun on one UTC day (`YYYY-MM-DD`). `tasks`: merged; `sentBackShare`: of the tasks with recorded rounds, those a check, a review, a conflict, a retry or the like sent back; a round a message opened does not count.

<a id="interface-InsightTask"></a>

**`InsightTask`** · `src/frontend/lib/factory-answers/answers.ts:948` · type · ×0 files · ×0 uses

```ts
export type InsightTask
```

A task of the scope that left `pending`. `cost`: its own runs and its scouts', its reviews not counted; `rounds`: 0 without a coder or documenter row.

<a id="interface-LaunchComposition"></a>

**`LaunchComposition`** · `src/frontend/lib/factory-answers/answers.ts:995` · type · ×0 files · ×0 uses

```ts
export type LaunchComposition
```

Launch contexts of a role: chars summed over `launches`, `share` of their sum.

<a id="interface-ListedTask"></a>

**`ListedTask`** · `src/frontend/lib/factory-answers/answers.ts:391` · type · ×0 files · ×0 uses

```ts
export type ListedTask
```

A row of `tasks.list`: the view without the texts and histories that grow with its rounds; `tasks.get` answers those.

<a id="interface-MAP_VIEW_ROLES"></a>

**`MAP_VIEW_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:1670` · constant · ×0 files · ×0 uses

```ts
export const MAP_VIEW_ROLES
```

`orchestrator` is the orchestrator, `coder` every role launched on a task's paths.

<a id="interface-MachineSample"></a>

**`MachineSample`** · `src/frontend/lib/factory-answers/answers.ts:1105-1115` · type · ×0 files · ×0 uses

```ts
export type MachineSample
```

The whole machine at one moment. `heavy`: the group of all measured commands; `agents`: everything else the factory runs.

<a id="interface-MapCoverage"></a>

**`MapCoverage`** · `src/frontend/lib/factory-answers/answers.ts:989` · type · ×0 files · ×0 uses

```ts
export type MapCoverage
```

File counts of a repository's map by state.

<a id="interface-MapPartKind"></a>

**`MapPartKind`** · `src/frontend/lib/factory-answers/answers.ts:1673` · type · ×0 files · ×0 uses

```ts
export type MapPartKind
```

`always`: in every launch context of the role; `on-demand`: in a launch whose goal or task names the directory.

<a id="interface-MergeData"></a>

**`MergeData`** · `src/frontend/lib/factory-answers/answers.ts:82-90` · interface · ×0 files · ×0 uses

```ts
export interface MergeData
```

<a id="interface-MessageRole"></a>

**`MessageRole`** · `src/frontend/lib/factory-answers/answers.ts:1565` · type · ×0 files · ×0 uses

```ts
export type MessageRole
```

<a id="interface-MinorFinding"></a>

**`MinorFinding`** · `src/frontend/lib/factory-answers/answers.ts:74-81` · interface · ×0 files · ×0 uses

```ts
export interface MinorFinding extends FindingDetail
```

A medium finding as stored (`TaskView.minors`, `WaveView.minors`): never starts a round, kept with its review's round.

<a id="interface-ModelRole"></a>

**`ModelRole`** · `src/frontend/lib/factory-answers/answers.ts:208` · type · ×0 files · ×0 uses

```ts
export type ModelRole
```

<a id="interface-ModelSettings"></a>

**`ModelSettings`** · `src/frontend/lib/factory-answers/answers.ts:213` · type · ×0 files · ×0 uses

```ts
export type ModelSettings
```

<a id="interface-NoteData"></a>

**`NoteData`** · `src/frontend/lib/factory-answers/answers.ts:194-200` · interface · ×0 files · ×0 uses

```ts
export interface NoteData
```

A coder's note, only in records from before the message pools; `task`: the wave task a handover went to.

<a id="interface-OrchestratorFigures"></a>

**`OrchestratorFigures`** · `src/frontend/lib/factory-answers/answers.ts:846-854` · interface · ×0 files · ×0 uses

```ts
export interface OrchestratorFigures
```

<a id="interface-OutputTokens"></a>

**`OutputTokens`** · `src/frontend/lib/factory-answers/answers.ts:793` · type · ×0 files · ×0 uses

```ts
export type OutputTokens
```

Output tokens by kind. `reasoning`: as the provider reported it (`usage.reasoning`, 0 when absent); `toolArguments`: estimated; `text`: the rest of `total`, never below 0.

<a id="interface-PlanSpecification"></a>

**`PlanSpecification`** · `src/frontend/lib/factory-answers/answers.ts:689-700` · interface · ×0 files · ×0 uses

```ts
export interface PlanSpecification
```

One brainstorm specification of the plan, as stored on its record; ids `specification-<n>`.

<a id="interface-PlanState"></a>

**`PlanState`** · `src/frontend/lib/factory-answers/answers.ts:625-645` · interface · ×0 files · ×0 uses

```ts
export interface PlanState
```

<a id="interface-PointsSummary"></a>

**`PointsSummary`** · `src/frontend/lib/factory-answers/answers.ts:612-621` · interface · ×0 files · ×0 uses

```ts
export interface PointsSummary
```

The counts of a merged wave's points (`points` event, `WaveFold.points`).

<a id="interface-PressurePoint"></a>

**`PressurePoint`** · `src/frontend/lib/factory-answers/answers.ts:1143-1155` · type · ×0 files · ×0 uses

```ts
export type PressurePoint
```

One of at most 120 equal spans of the window; a span without a sample is left out. Shares are the span's means, 0..1.

<a id="interface-QuestionData"></a>

**`QuestionData`** · `src/frontend/lib/factory-answers/answers.ts:169-176` · interface · ×0 files · ×0 uses

```ts
export interface QuestionData
```

What the coder asked its partner, the wave's orchestrator or its supervisor, with `intercom`.

<a id="interface-REVIEW_SCOPES"></a>

**`REVIEW_SCOPES`** · `src/frontend/lib/factory-answers/answers.ts:487-492` · constant · ×0 files · ×0 uses

```ts
export const REVIEW_SCOPES
```

<a id="interface-ROUND_TRIGGERS"></a>

**`ROUND_TRIGGERS`** · `src/frontend/lib/factory-answers/answers.ts:789` · constant · ×0 files · ×0 uses

```ts
export const ROUND_TRIGGERS
```

What opened a task's round.

<a id="interface-ReviewData"></a>

**`ReviewData`** · `src/frontend/lib/factory-answers/answers.ts:144-160` · interface · ×0 files · ×0 uses

```ts
export interface ReviewData
```

<a id="interface-ReviewFindingRow"></a>

**`ReviewFindingRow`** · `src/frontend/lib/factory-answers/answers.ts:1600-1620` · type · ×0 files · ×0 uses

```ts
export type ReviewFindingRow
```

Keyed by `review` and `finding`; the answers, settlements, ruling and point of a workspace's finding are not the factory's.

<a id="interface-ReviewScope"></a>

**`ReviewScope`** · `src/frontend/lib/factory-answers/answers.ts:494` · type · ×0 files · ×0 uses

```ts
export type ReviewScope
```

How much of a change a review's diff held, not what its reviewer chose to read.

<a id="interface-ReviewStatus"></a>

**`ReviewStatus`** · `src/frontend/lib/factory-answers/answers.ts:117` · type · ×0 files · ×0 uses

```ts
export type ReviewStatus
```

<a id="interface-ReviewTextRow"></a>

**`ReviewTextRow`** · `src/frontend/lib/factory-answers/answers.ts:1629-1644` · type · ×0 files · ×0 uses

```ts
export type ReviewTextRow
```

<a id="interface-ReviewerFigures"></a>

**`ReviewerFigures`** · `src/frontend/lib/factory-answers/answers.ts:855-864` · interface · ×0 files · ×0 uses

```ts
export interface ReviewerFigures
```

<a id="interface-RoundData"></a>

**`RoundData`** · `src/frontend/lib/factory-answers/answers.ts:138-141` · interface · ×0 files · ×0 uses

```ts
export interface RoundData
```

<a id="interface-RuntimeInsight"></a>

**`RuntimeInsight`** · `src/frontend/lib/factory-answers/answers.ts:1017-1020` · type · ×0 files · ×0 uses

```ts
export type RuntimeInsight
```

`breakdown` null: the wave predates the run facts; `total`: the covered waves' breakdowns summed, null: none covered.

<a id="interface-RuntimePart"></a>

**`RuntimePart`** · `src/frontend/lib/factory-answers/answers.ts:1006` · type · ×0 files · ×0 uses

```ts
export type RuntimePart
```

<a id="interface-STANDSTILL_CAUSES"></a>

**`STANDSTILL_CAUSES`** · `src/frontend/lib/factory-answers/answers.ts:529-534` · constant · ×0 files · ×0 uses

```ts
export const STANDSTILL_CAUSES
```

Why a building wave stands still; the first that applies, in this order.

<a id="interface-ScoutFigures"></a>

**`ScoutFigures`** · `src/frontend/lib/factory-answers/answers.ts:865-868` · interface · ×0 files · ×0 uses

```ts
export interface ScoutFigures
```

<a id="interface-ScoutRow"></a>

**`ScoutRow`** · `src/frontend/lib/factory-answers/answers.ts:527` · type · ×0 files · ×0 uses

```ts
export type ScoutRow
```

A scout as a view row: `usage` its own calls (cost in dollars, unrounded; null: unknown), `context` the tokens its session holds now.

<a id="interface-ScoutState"></a>

**`ScoutState`** · `src/frontend/lib/factory-answers/answers.ts:258` · type · ×0 files · ×0 uses

```ts
export type ScoutState
```

<a id="interface-SeverityCount"></a>

**`SeverityCount`** · `src/frontend/lib/factory-answers/answers.ts:1483` · type · ×0 files · ×0 uses

```ts
export type SeverityCount
```

<a id="interface-SlotWait"></a>

**`SlotWait`** · `src/frontend/lib/factory-answers/answers.ts:302` · type · ×0 files · ×0 uses

```ts
export type SlotWait
```

What a runner waits for: cores of the machine's budget (`core-budget.ts`) or a pi-slot.

<a id="interface-SpecificationContracts"></a>

**`SpecificationContracts`** · `src/frontend/lib/factory-answers/answers.ts:646` · type · ×0 files · ×0 uses

```ts
export type SpecificationContracts
```

<a id="interface-SpecificationState"></a>

**`SpecificationState`** · `src/frontend/lib/factory-answers/answers.ts:704` · type · ×0 files · ×0 uses

```ts
export type SpecificationState
```

`waves`: the tags of the plan's waves that name the specification, oldest first. `cost`: the sum of their known costs (dollars), null when none is known.

<a id="interface-Standstill"></a>

**`Standstill`** · `src/frontend/lib/factory-answers/answers.ts:537-549` · type · ×0 files · ×0 uses

```ts
export type Standstill
```

A building wave of which nothing runs, nothing can start and nobody was asked (`standstillOf`).

<a id="interface-StandstillCause"></a>

**`StandstillCause`** · `src/frontend/lib/factory-answers/answers.ts:535` · type · ×0 files · ×0 uses

```ts
export type StandstillCause
```

<a id="interface-StateData"></a>

**`StateData`** · `src/frontend/lib/factory-answers/answers.ts:161-165` · interface · ×0 files · ×0 uses

```ts
export interface StateData
```

<a id="interface-SubjectUsage"></a>

**`SubjectUsage`** · `src/frontend/lib/factory-answers/answers.ts:1141` · type · ×0 files · ×0 uses

```ts
export type SubjectUsage
```

What worked for one subject: its agents' launches and its measured commands.

<a id="interface-TASK_ACTIONS"></a>

**`TASK_ACTIONS`** · `src/frontend/lib/factory-answers/answers.ts:310` · constant · ×0 files · ×0 uses

```ts
export const TASK_ACTIONS
```

<a id="interface-THINKING_LEVELS"></a>

**`THINKING_LEVELS`** · `src/frontend/lib/factory-answers/answers.ts:444` · constant · ×0 files · ×0 uses

```ts
export const THINKING_LEVELS
```

The thinking levels of a wave's orchestrator, lowest first.

<a id="interface-TaskAgents"></a>

**`TaskAgents`** · `src/frontend/lib/factory-answers/answers.ts:92-94` · interface · ×0 files · ×0 uses

```ts
export interface TaskAgents
```

A task's launches, written once by `launchTask`: they do not change between rounds.

<a id="interface-TaskData"></a>

**`TaskData`** · `src/frontend/lib/factory-answers/answers.ts:122-137` · interface · ×0 files · ×0 uses

```ts
export interface TaskData
```

What the `factory-task` entry records of a task.

<a id="interface-TaskRound"></a>

**`TaskRound`** · `src/frontend/lib/factory-answers/answers.ts:1175-1189` · type · ×0 files · ×0 uses

```ts
export type TaskRound
```

One round of a task; cost in dollars. Its times and cost come from `CoderTime`, null for a wave kept without it.

<a id="interface-TaskViewRound"></a>

**`TaskViewRound`** · `src/frontend/lib/factory-answers/answers.ts:96-100` · interface · ×0 files · ×0 uses

```ts
export interface TaskViewRound
```

A round of a task and the agents it ran with (`TaskView.rounds`).

<a id="interface-TestSelection"></a>

**`TestSelection`** · `src/frontend/lib/factory-answers/answers.ts:102` · type · ×0 files · ×0 uses

```ts
export type TestSelection
```

What a gate step said it ran: `selected` of `total` test files, or every test for `all`, the reason.

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/lib/factory-answers/answers.ts:445` · type · ×0 files · ×0 uses

```ts
export type ThinkingLevel
```

<a id="interface-TierModels"></a>

**`TierModels`** · `src/frontend/lib/factory-answers/answers.ts:209` · type · ×0 files · ×0 uses

```ts
export type TierModels
```

<a id="interface-TimeShare"></a>

**`TimeShare`** · `src/frontend/lib/factory-answers/answers.ts:992` · type · ×0 files · ×0 uses

```ts
export type TimeShare
```

ms and its share (0..1) of the whole it is part of; share null when that whole is 0.

<a id="interface-Timeout"></a>

**`Timeout`** · `src/frontend/lib/factory-answers/answers.ts:248` · type · ×0 files · ×0 uses

```ts
export type Timeout
```

A limit a step ran into: what timed out, after how long.

<a id="interface-ToolProbes"></a>

**`ToolProbes`** · `src/frontend/lib/factory-answers/answers.ts:1038` · type · ×0 files · ×0 uses

```ts
export type ToolProbes
```

Probes of a tool, from the tool-failure logs.

<a id="interface-ToolUse"></a>

**`ToolUse`** · `src/frontend/lib/factory-answers/answers.ts:797` · type · ×0 files · ×0 uses

```ts
export type ToolUse
```

One tool's calls by one agent: `outTokens` their arguments written, `inTokens` their results read, both estimated.

<a id="interface-TrendPoint"></a>

**`TrendPoint`** · `src/frontend/lib/factory-answers/answers.ts:1069` · type · ×0 files · ×0 uses

```ts
export type TrendPoint
```

One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks.

<a id="interface-UI_CHECK_RESULTS"></a>

**`UI_CHECK_RESULTS`** · `src/frontend/lib/factory-answers/answers.ts:61` · constant · ×0 files · ×0 uses

```ts
export const UI_CHECK_RESULTS
```

<a id="interface-UiCheckResult"></a>

**`UiCheckResult`** · `src/frontend/lib/factory-answers/answers.ts:62` · type · ×0 files · ×0 uses

```ts
export type UiCheckResult
```

<a id="interface-UsageSubject"></a>

**`UsageSubject`** · `src/frontend/lib/factory-answers/answers.ts:1082` · type · ×0 files · ×0 uses

```ts
export type UsageSubject
```

Whom a command or agent works for; every field null when unknown.

<a id="interface-WAKE_REASONS"></a>

**`WAKE_REASONS`** · `src/frontend/lib/factory-answers/answers.ts:221-245` · constant · ×0 files · ×0 uses

```ts
export const WAKE_REASONS
```

Why a wave's orchestrator was woken for one turn.

<a id="interface-WAVES_LIST_SHORT_PARTS"></a>

**`WAVES_LIST_SHORT_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:1450` · constant · ×0 files · ×0 uses

```ts
export const WAVES_LIST_SHORT_PARTS
```

The parts a call gets only by name.

<a id="interface-WORKSPACE_ACTIONS"></a>

**`WORKSPACE_ACTIONS`** · `src/frontend/lib/factory-answers/answers.ts:1649` · constant · ×0 files · ×0 uses

```ts
export const WORKSPACE_ACTIONS
```

The actions whose acceptance depends on the workspace's state.

<a id="interface-WakeReason"></a>

**`WakeReason`** · `src/frontend/lib/factory-answers/answers.ts:246` · type · ×0 files · ×0 uses

```ts
export type WakeReason
```

<a id="interface-WaveDeclaration"></a>

**`WaveDeclaration`** · `src/frontend/lib/factory-answers/answers.ts:454-486` · interface · ×0 files · ×0 uses

```ts
export interface WaveDeclaration
```

Line 1 of a wave's file. `base`: the commit the wave branched from; `origin`: the declaring Pi session's id. `after`:
the ids of the waves it waits for (absent: none); such a wave is declared `queued`, its branch cut at the target's
tip: its `start` event moves it to the target's tip, its new `base` (off the target: a stack commit of an earlier release).
A wave without `after` starts at once on `base`, even while its `proof` runs: its tasks wait for the proof to pass.

<a id="interface-WaveDependency"></a>

**`WaveDependency`** · `src/frontend/lib/factory-answers/answers.ts:447` · interface · ×0 files · ×0 uses

```ts
export interface WaveDependency
```

A cross-repository dependency of a plan wave: the primary checkout of the other repository and the full sha it is provided at.

<a id="interface-WaveFinding"></a>

**`WaveFinding`** · `src/frontend/lib/factory-answers/answers.ts:251-257` · interface · ×0 files · ×0 uses

```ts
export interface WaveFinding
```

A reported finding as a wave shows it; `task` null: not a task's.

<a id="interface-WaveFlow"></a>

**`WaveFlow`** · `src/frontend/lib/factory-answers/answers.ts:899-906` · interface · ×0 files · ×0 uses

```ts
export interface WaveFlow
```

How the wave's time flowed between its tasks and agents.

<a id="interface-WaveGate"></a>

**`WaveGate`** · `src/frontend/lib/factory-answers/answers.ts:517` · type · ×0 files · ×0 uses

```ts
export type WaveGate
```

`flaky`: the failing test names (else the commands) of the steps that failed and then passed on their rerun; absent when none.

<a id="interface-WaveMerge"></a>

**`WaveMerge`** · `src/frontend/lib/factory-answers/answers.ts:523` · type · ×0 files · ×0 uses

```ts
export type WaveMerge
```

The commit range that reached the target: `to`, the wave's commit on the target (of a plan's wave a merge commit, else
its one commit), with `ref`, the ref that keeps the wave's last commit, and `commits`, how many. A wave of an earlier
release has `ref` and `commits` or not.

<a id="interface-WaveOverrides"></a>

**`WaveOverrides`** · `src/frontend/lib/factory-answers/answers.ts:442` · type · ×0 files · ×0 uses

```ts
export type WaveOverrides
```

The settings `waves.start` got, stored with the wave. Its tasks start with `models` and `maxRounds` from them,
`branch` = the wave's central branch. A declaration recorded with `squash` keeps the key; nothing reads it.

<a id="interface-WaveParallelism"></a>

**`WaveParallelism`** · `src/frontend/lib/factory-answers/answers.ts:1032` · type · ×0 files · ×0 uses

```ts
export type WaveParallelism
```

Sum of a wave's rows' known wallMs over its wall time; `coders*` from the table's flow.

<a id="interface-WaveReason"></a>

**`WaveReason`** · `src/frontend/lib/factory-answers/answers.ts:437` · type · ×0 files · ×0 uses

```ts
export type WaveReason
```

<a id="interface-WaveTaskState"></a>

**`WaveTaskState`** · `src/frontend/lib/factory-answers/answers.ts:705` · type · ×0 files · ×0 uses

```ts
export type WaveTaskState
```

<a id="interface-WaveTime"></a>

**`WaveTime`** · `src/frontend/lib/factory-answers/answers.ts:610` · type · ×0 files · ×0 uses

```ts
export type WaveTime
```

Wall time in ms. Parallel tasks sum, so the parts may exceed `total` (from its first `building` to its end or now).

<a id="interface-WaveUpdate"></a>

**`WaveUpdate`** · `src/frontend/lib/factory-answers/answers.ts:525` · type · ×0 files · ×0 uses

```ts
export type WaveUpdate
```

One `update` event as `waves.get` shows it: the task's `key` (null: the wave's own) and the fields it changed.

<a id="interface-WavesListPartsAnswer"></a>

**`WavesListPartsAnswer`** · `src/frontend/lib/factory-answers/answers.ts:1452` · type · ×0 files · ×0 uses

```ts
export type WavesListPartsAnswer
```

The answer of `waves.list` with `parts`: `version` and the parts named, any other absent.

<a id="interface-Window"></a>

**`Window`** · `src/frontend/lib/factory-answers/answers.ts:1464` · type · ×0 files · ×0 uses

```ts
export type Window
```

Which plans the per-task numbers span: `all` and `listed` every plan given (`listed`: a listing's window of `ms`), `plans` the newest `n`.

<a id="interface-factoryIdFaults"></a>

**`factoryIdFaults`** · `src/frontend/lib/factory-answers/answers.ts:737-743` · function · ×0 files · ×0 uses

```ts
export function factoryIdFaults(text: string): string[]
```

One fault per kind of factory ID or trailer `text` holds: a repository's history names none.

<a id="interface-titleLimitFaults"></a>

**`titleLimitFaults`** · `src/frontend/lib/factory-answers/answers.ts:746-751` · function · ×0 files · ×0 uses

```ts
export function titleLimitFaults(title: string): string[]
```

The faults of length and characters, which a title of any form has to be free of.
