# `src/frontend/lib/factory-answers`

The frontend's local copy of what the agent factory publishes: its actions, answer types, sample data and shared texts.

The agent factory runs coding agents in the background and lives in a package of its own. This copy lets the app's factory and agent views type and check the factory's data, check a task title before a start, and word a task, orchestrator or review as Pi does, without depending on that package. A sync script writes the files from `packages/agent-factory` of the same checkout, and the check pipeline fails while one is stale. Most answer types are written by hand in `answers.ts`; those the factory describes by a schema, such as a workspace's, are generated from it into `generated-answers.ts`, which `answers.ts` passes on. The samples are typed against the types, so one that no longer fits fails the type check. Each versioned answer has its version number here; the frontend compares the version an answer carries with its own table in `src/frontend/lib/domain/factoryAnswers.ts` instead.

## Boundaries

- The files change in packages/agent-factory and are written here by scripts/sync-factory-answers.sh, never edited by hand
- Must not import anything from outside the directory: the files have to check without Bun, Node or Pi types
- Describes the factory's behaviour and does not define it: changing a file here changes nothing the factory accepts or answers

## Where to change

- Look up why the factory refuses a call that fits its parameter schema: `src/frontend/lib/factory-answers/actions.json`
- Find out what a field of a factory answer means and when it is null: `src/frontend/lib/factory-answers/answers.ts`, `src/frontend/lib/factory-answers/generated-answers.ts`

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`action-names.ts`](factory-answers/action-names.ts.md)           | Generated list of the names of all agent factory actions, as a type the frontend calls them by. |
| [`actions.json`](factory-answers/actions.json.md)                 | Catalogue of the actions the agent factory accepts: what each does, its parameters and whether it changes state |
| [`answer-samples.ts`](factory-answers/answer-samples.ts.md)       | Generated example of each versioned agent-factory answer, type-checked against the copied answer types. |
| [`answers.ts`](factory-answers/answers.ts.md)                     | Generated copy of the agent factory's answer types, commit title check and shared constants that the frontend reads. |
| [`detail-text.ts`](factory-answers/detail-text.ts.md)             | Generated copy of the factory's code that words task messages, reviews, orchestrator work and plan stage as markdown. |
| [`generated-answers.ts`](factory-answers/generated-answers.ts.md) | Generated copy of the factory's published types and limits that are derived from its schemas. |

## Imported by

- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/factory/panel/`](../features/factory/panel.md)
- [`src/frontend/features/factory/panel/planGraph/`](../features/factory/panel/planGraph.md)
- [`src/frontend/features/mobile/new/`](../features/mobile/new.md)
- [`src/frontend/features/pi/repo-map/`](../features/pi/repo-map.md)
- [`src/frontend/features/pi/session-page/`](../features/pi/session-page.md)
- [`src/frontend/lib/client/state/`](client/state.md)
- [`src/frontend/lib/domain/`](domain.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentType`](factory-answers/answers.ts.md#interface-AgentType) | type | ×11 | ×25 |  | `src/frontend/lib/factory-answers/answers.ts:786` |
| [`WorkGraph`](factory-answers/generated-answers.ts.md#interface-WorkGraph) | re-export | ×10 | ×17 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkGraph`](factory-answers/generated-answers.ts.md#interface-WorkGraph) | type | ×10 | ×17 |  | `src/frontend/lib/factory-answers/generated-answers.ts:248-250` |
| [`BrainstormSettledPlan`](factory-answers/answers.ts.md#interface-BrainstormSettledPlan) | type | ×5 | ×6 | An ended plan as its closed row shows it. | `src/frontend/lib/factory-answers/answers.ts:1399-1410` |
| [`WorkNode`](factory-answers/generated-answers.ts.md#interface-WorkNode) | re-export | ×5 | ×46 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkNode`](factory-answers/generated-answers.ts.md#interface-WorkNode) | type | ×5 | ×46 |  | `src/frontend/lib/factory-answers/generated-answers.ts:222-246` |
| [`Tier`](factory-answers/answers.ts.md#interface-Tier) | type | ×4 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:206` |
| [`AgentRow`](factory-answers/answers.ts.md#interface-AgentRow) | interface | ×3 | ×7 | One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it. | `src/frontend/lib/factory-answers/answers.ts:1357-1373` |
| [`BrainstormRecordName`](factory-answers/answers.ts.md#interface-BrainstormRecordName) | type | ×3 | ×14 |  | `src/frontend/lib/factory-answers/answers.ts:713` |
| [`ConfigForm`](factory-answers/answers.ts.md#interface-ConfigForm) | interface | ×3 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:1723-1741` |
| [`FormChange`](factory-answers/answers.ts.md#interface-FormChange) | interface | ×3 | ×2 | One changed value: `yaml` is a section's text, `value` any other; neither or null takes the key out of the file. | `src/frontend/lib/factory-answers/answers.ts:1717-1721` |
| [`MapAgentView`](factory-answers/answers.ts.md#interface-MapAgentView) | interface | ×3 | ×7 | `note` only when the map cannot be read: then `parts` is empty. | `src/frontend/lib/factory-answers/answers.ts:1677-1685` |
| [`MapViewRole`](factory-answers/answers.ts.md#interface-MapViewRole) | type | ×3 | ×9 |  | `src/frontend/lib/factory-answers/answers.ts:1671` |
| [`SessionLanding`](factory-answers/answers.ts.md#interface-SessionLanding) | type | ×3 | ×4 | One merge a session brought about, of `repos.landings`. | `src/frontend/lib/factory-answers/answers.ts:1692` |
| [`ShownField`](factory-answers/answers.ts.md#interface-ShownField) | type | ×3 | ×7 | One field: where it stands in the file, how it is shown and what holds while it is not set (null: nothing). | `src/frontend/lib/factory-answers/answers.ts:1714` |
| [`WavesListPart`](factory-answers/answers.ts.md#interface-WavesListPart) | type | ×3 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:1446` |
| [`BrainstormItem`](factory-answers/answers.ts.md#interface-BrainstormItem) | type | ×2 | ×2 | A brainstorm record's item as memory-store stores it: its record's fields beside these. | `src/frontend/lib/factory-answers/answers.ts:21` |
| [`COMMIT_TITLE_RE`](factory-answers/answers.ts.md#interface-COMMIT_TITLE_RE) | constant | ×2 | ×2 | A conventional commit subject: the form the title of a task or wave must have. | `src/frontend/lib/factory-answers/answers.ts:718` |
| [`CONTEXT_PART_KINDS`](factory-answers/answers.ts.md#interface-CONTEXT_PART_KINDS) | constant | ×2 | ×3 | Every kind of part in an agent's first context. | `src/frontend/lib/factory-answers/answers.ts:981` |
| [`FactoryActionName`](factory-answers/action-names.ts.md#interface-FactoryActionName) | type | ×2 | ×2 | Generated by scripts/sync-factory-answers.sh from `factory actions --json`: do not edit, rerun the script. | `src/frontend/lib/factory-answers/action-names.ts:2-85` |
| [`FiveNumbers`](factory-answers/answers.ts.md#interface-FiveNumbers) | type | ×2 | ×2 | Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default). | `src/frontend/lib/factory-answers/answers.ts:946` |
| [`GraphCommit`](factory-answers/answers.ts.md#interface-GraphCommit) | type | ×2 | ×3 | A merged task's commit: git's short hash and its subject line. | `src/frontend/lib/factory-answers/answers.ts:768` |
| [`GraphTokens`](factory-answers/answers.ts.md#interface-GraphTokens) | type | ×2 | ×2 | `input` the uncached input: the four never overlap. | `src/frontend/lib/factory-answers/answers.ts:764` |
| [`HandOverCounts`](factory-answers/answers.ts.md#interface-HandOverCounts) | type | ×2 | ×4 | The hand-overs of one role on one path (contract hand-over-figures); null: the stored data cannot tell. | `src/frontend/lib/factory-answers/answers.ts:967-979` |
| [`InsightSummary`](factory-answers/answers.ts.md#interface-InsightSummary) | type | ×2 | ×4 | What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`. | `src/frontend/lib/factory-answers/answers.ts:1216-1231` |
| [`MapViewPart`](factory-answers/answers.ts.md#interface-MapViewPart) | type | ×2 | ×5 | One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always… | `src/frontend/lib/factory-answers/answers.ts:1675` |
| [`OrchestratorView`](factory-answers/answers.ts.md#interface-OrchestratorView) | interface | ×2 | ×2 | A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of… | `src/frontend/lib/factory-answers/answers.ts:1378-1395` |
| [`RUNTIME_PARTS`](factory-answers/answers.ts.md#interface-RUNTIME_PARTS) | constant | ×2 | ×2 | A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`. | `src/frontend/lib/factory-answers/answers.ts:1005` |
| [`RoleContext`](factory-answers/answers.ts.md#interface-RoleContext) | type | ×2 | ×4 | Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no… | `src/frontend/lib/factory-answers/answers.ts:997-1002` |
| [`RoleInsight`](factory-answers/answers.ts.md#interface-RoleInsight) | interface | ×2 | ×3 | One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a… | `src/frontend/lib/factory-answers/answers.ts:952-965` |
| [`RoleSum`](factory-answers/answers.ts.md#interface-RoleSum) | interface | ×2 | ×3 | Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and… | `src/frontend/lib/factory-answers/answers.ts:892-897` |
| [`RuntimeBreakdown`](factory-answers/answers.ts.md#interface-RuntimeBreakdown) | type | ×2 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:1009-1015` |
| [`SpecificationOutcome`](factory-answers/answers.ts.md#interface-SpecificationOutcome) | type | ×2 | ×5 | A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null… | `src/frontend/lib/factory-answers/answers.ts:1059-1065` |
| [`TIERS`](factory-answers/answers.ts.md#interface-TIERS) | constant | ×2 | ×2 | The model tiers a project names, the least capable first; `roles` say which role runs on which. `cheap` is no agent's:… | `src/frontend/lib/factory-answers/answers.ts:205` |
| [`Usage`](factory-answers/answers.ts.md#interface-Usage) | type | ×2 | ×2 | Tokens and cost (dollars) of model calls; `input` is uncached input tokens. | `src/frontend/lib/factory-answers/answers.ts:219` |
| [`WaveView`](factory-answers/answers.ts.md#interface-WaveView) | interface | ×2 | ×3 | A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks. | `src/frontend/lib/factory-answers/answers.ts:551-608` |
| [`WorkKind`](factory-answers/generated-answers.ts.md#interface-WorkKind) | re-export | ×2 | ×3 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkKind`](factory-answers/generated-answers.ts.md#interface-WorkKind) | type | ×2 | ×3 |  | `src/frontend/lib/factory-answers/generated-answers.ts:178` |
| [`commitTitleFaults`](factory-answers/answers.ts.md#interface-commitTitleFaults) | function | ×2 | ×2 | Every fault of a commit title, [] for none. | `src/frontend/lib/factory-answers/answers.ts:754-758` |
| [`AgentLaunch`](factory-answers/answers.ts.md#interface-AgentLaunch) | interface | ×1 | ×1 | One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed. | `src/frontend/lib/factory-answers/answers.ts:43-49` |
| [`ArchitectView`](factory-answers/answers.ts.md#interface-ArchitectView) | interface | ×1 | ×1 | The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file; `time`… | `src/frontend/lib/factory-answers/answers.ts:663-673` |
| [`BrainstormAnswer`](factory-answers/answers.ts.md#interface-BrainstormAnswer) | type | ×1 | ×2 | The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs, its relation graph and the… | `src/frontend/lib/factory-answers/answers.ts:1397` |
| [`BrainstormDetails`](factory-answers/answers.ts.md#interface-BrainstormDetails) | type | ×1 | ×1 | The answer of `brainstorm.details`; an id asked for that is unknown, or no ended plan, is left out. | `src/frontend/lib/factory-answers/answers.ts:1420-1424` |
| [`BrainstormLog`](factory-answers/answers.ts.md#interface-BrainstormLog) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:759` |
| [`BrainstormPlanPart`](factory-answers/answers.ts.md#interface-BrainstormPlanPart) | type | ×1 | ×1 | What hangs under one ended plan: its waves, tasks, agents, points and feedback, each list in the order of the whole… | `src/frontend/lib/factory-answers/answers.ts:1418` |
| [`ComparedGroup`](factory-answers/answers.ts.md#interface-ComparedGroup) | type | ×1 | ×1 | The figures of the waves whose coders ran on `coderModels`; null: all waves of the side. | `src/frontend/lib/factory-answers/answers.ts:1263-1276` |
| [`ContextPartKind`](factory-answers/answers.ts.md#interface-ContextPartKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:982` |
| [`ErrorLog`](factory-answers/answers.ts.md#interface-ErrorLog) | type | ×1 | ×3 | Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider`… | `src/frontend/lib/factory-answers/answers.ts:1051-1056` |
| [`GATE_KINDS`](factory-answers/answers.ts.md#interface-GATE_KINDS) | constant | ×1 | ×1 | `merge_batch`: one run for several merges of the queue, recorded for the merge that ran it. | `src/frontend/lib/factory-answers/answers.ts:984` |
| [`GateKind`](factory-answers/answers.ts.md#interface-GateKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:985` |
| [`GateTime`](factory-answers/answers.ts.md#interface-GateTime) | type | ×1 | ×1 | Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those… | `src/frontend/lib/factory-answers/answers.ts:1008` |
| [`GraphNode`](factory-answers/answers.ts.md#interface-GraphNode) | type | ×1 | ×1 | `state`: a wave's stage, a task's state, an agent's status; null for a brainstorm record. `cost` (dollars, unrounded)… | `src/frontend/lib/factory-answers/answers.ts:781` |
| [`GraphNodeKind`](factory-answers/answers.ts.md#interface-GraphNodeKind) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:761` |
| [`GraphSpan`](factory-answers/answers.ts.md#interface-GraphSpan) | type | ×1 | ×2 | ISO times; `end` null while it runs or does not rest, never earlier than `start`. | `src/frontend/lib/factory-answers/answers.ts:766` |
| [`InsightFinding`](factory-answers/answers.ts.md#interface-InsightFinding) | type | ×1 | ×2 | One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline;… | `src/frontend/lib/factory-answers/answers.ts:1212` |
| [`InsightLane`](factory-answers/answers.ts.md#interface-InsightLane) | type | ×1 | ×6 | One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown. | `src/frontend/lib/factory-answers/answers.ts:1067` |
| [`InsightOutlier`](factory-answers/answers.ts.md#interface-InsightOutlier) | type | ×1 | ×4 | An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `&lt;type>:&lt;id>`… | `src/frontend/lib/factory-answers/answers.ts:950` |
| [`Insights`](factory-answers/answers.ts.md#interface-Insights) | interface | ×1 | ×1 | The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave,… | `src/frontend/lib/factory-answers/answers.ts:1304-1349` |
| [`MODEL_ROLES`](factory-answers/answers.ts.md#interface-MODEL_ROLES) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:207` |
| [`MachineInsight`](factory-answers/answers.ts.md#interface-MachineInsight) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:1156-1172` |
| [`MachineUsage`](factory-answers/answers.ts.md#interface-MachineUsage) | type | ×1 | ×1 | Every figure is null when it could not be measured. | `src/frontend/lib/factory-answers/answers.ts:1073-1080` |
| [`OrchestrationOverhead`](factory-answers/answers.ts.md#interface-OrchestrationOverhead) | type | ×1 | ×2 | Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to… | `src/frontend/lib/factory-answers/answers.ts:1026-1029` |
| [`PROVIDER_EVENT_KINDS`](factory-answers/answers.ts.md#interface-PROVIDER_EVENT_KINDS) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:986` |
| [`ParallelismInsight`](factory-answers/answers.ts.md#interface-ParallelismInsight) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:1033` |
| [`PlanAnswer`](factory-answers/answers.ts.md#interface-PlanAnswer) | type | ×1 | ×2 | The answer of `plans.get`. `standing`: where the whole plan stands over all its repositories, as its node in… | `src/frontend/lib/factory-answers/answers.ts:708` |
| [`PlanView`](factory-answers/answers.ts.md#interface-PlanView) | interface | ×1 | ×1 | A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.… | `src/frontend/lib/factory-answers/answers.ts:651-658` |
| [`Promotion`](factory-answers/answers.ts.md#interface-Promotion) | interface | ×1 | ×1 | A promotion of the release to its repository's master head (`release.promote`). | `src/frontend/lib/factory-answers/answers.ts:401-414` |
| [`ProviderEventKind`](factory-answers/answers.ts.md#interface-ProviderEventKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:987` |
| [`RATE_LIMIT_WAIT_REASON`](factory-answers/answers.ts.md#interface-RATE_LIMIT_WAIT_REASON) | constant | ×1 | ×1 | Starts the reason of a `running` task whose coder waits for the provider's rate limit; the time it goes on follows. | `src/frontend/lib/factory-answers/answers.ts:167` |
| [`ReleaseStatus`](factory-answers/answers.ts.md#interface-ReleaseStatus) | interface | ×1 | ×1 | `release.status`. | `src/frontend/lib/factory-answers/answers.ts:416-432` |
| [`ResolvedSettings`](factory-answers/answers.ts.md#interface-ResolvedSettings) | type | ×1 | ×1 | A repository's stored settings over the factory's defaults. | `src/frontend/lib/factory-answers/answers.ts:215` |
| [`RoleWaiting`](factory-answers/answers.ts.md#interface-RoleWaiting) | type | ×1 | ×3 | waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first. | `src/frontend/lib/factory-answers/answers.ts:1041` |
| [`Roles`](factory-answers/answers.ts.md#interface-Roles) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:210` |
| [`RoundTrigger`](factory-answers/answers.ts.md#interface-RoundTrigger) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:790` |
| [`ScoutAnswer`](factory-answers/answers.ts.md#interface-ScoutAnswer) | type | ×1 | ×2 | The answer of `scouts.get`. | `src/frontend/lib/factory-answers/answers.ts:300` |
| [`ScoutView`](factory-answers/answers.ts.md#interface-ScoutView) | interface | ×1 | ×1 | A scout as clients see it. `running`: its runner lives. `interrupted`: not final, its runner gone. | `src/frontend/lib/factory-answers/answers.ts:263-298` |
| [`SessionFigures`](factory-answers/answers.ts.md#interface-SessionFigures) | interface | ×1 | ×1 | What an agent's session files give, summed over its sessions. | `src/frontend/lib/factory-answers/answers.ts:799-820` |
| [`Settings`](factory-answers/answers.ts.md#interface-Settings) | interface | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:31-41` |
| [`SettingsSource`](factory-answers/answers.ts.md#interface-SettingsSource) | type | ×1 | ×1 | Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch. | `src/frontend/lib/factory-answers/answers.ts:217` |
| [`Spread`](factory-answers/answers.ts.md#interface-Spread) | type | ×1 | ×1 | Median and 95th percentile of the known values (linear interpolation, as `FiveNumbers`); null without one. | `src/frontend/lib/factory-answers/answers.ts:1118` |
| [`StandstillFigure`](factory-answers/answers.ts.md#interface-StandstillFigure) | type | ×1 | ×5 | The standstills of a plan ("" without one) by one cause that began in one week; `ms`: summed. | `src/frontend/lib/factory-answers/answers.ts:1287-1294` |
| [`StandstillInsight`](factory-answers/answers.ts.md#interface-StandstillInsight) | type | ×1 | ×1 | How often and how long waves stood still: stretches of at least 5 minutes in which nothing of a wave ran, nobody was… | `src/frontend/lib/factory-answers/answers.ts:1296-1302` |
| [`State`](factory-answers/answers.ts.md#interface-State) | type | ×1 | ×1 | `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a task… | `src/frontend/lib/factory-answers/answers.ts:30` |
| [`StoredSettings`](factory-answers/answers.ts.md#interface-StoredSettings) | type | ×1 | ×1 | Settings as stored or given: every key optional. | `src/frontend/lib/factory-answers/answers.ts:212` |
| [`SummaryWave`](factory-answers/answers.ts.md#interface-SummaryWave) | type | ×1 | ×1 | A wave a finding or the costliest list names; `figure`: its own figure in words. | `src/frontend/lib/factory-answers/answers.ts:1210` |
| [`TASK_ROLES`](factory-answers/answers.ts.md#interface-TASK_ROLES) | constant | ×1 | ×1 | Which system prompt a task's agent starts with; absent: coder. | `src/frontend/lib/factory-answers/answers.ts:202` |
| [`TaskActionName`](factory-answers/answers.ts.md#interface-TaskActionName) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:311` |
| [`TaskListRow`](factory-answers/answers.ts.md#interface-TaskListRow) | type | ×1 | ×1 | A task as a row of `tasks.list` with `rows`: the fields a list shows, each equal to the same field of `ListedTask`. | `src/frontend/lib/factory-answers/answers.ts:393-396` |
| [`TaskTime`](factory-answers/answers.ts.md#interface-TaskTime) | type | ×1 | ×1 | Where a task's time went, ms, each null when its source recorded nothing; the parts need not sum to its duration. | `src/frontend/lib/factory-answers/answers.ts:1191-1208` |
| [`TaskView`](factory-answers/answers.ts.md#interface-TaskView) | interface | ×1 | ×1 | A task as every client sees it. `running`: a live runner holds the task, or its launch is under way. | `src/frontend/lib/factory-answers/answers.ts:313-389` |
| [`TimelineData`](factory-answers/answers.ts.md#interface-TimelineData) | interface | ×1 | ×1 | `coder` and `user`: the text of a message; the others carry the `factory-*` entry's data unchanged. | `src/frontend/lib/factory-answers/answers.ts:178-188` |
| [`TimelineEntry`](factory-answers/answers.ts.md#interface-TimelineEntry) | type | ×1 | ×1 | One entry of `tasks.timeline`, discriminated on `kind`. | `src/frontend/lib/factory-answers/answers.ts:191` |
| [`TimelineKind`](factory-answers/answers.ts.md#interface-TimelineKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:189` |
| [`ToolFailures`](factory-answers/answers.ts.md#interface-ToolFailures) | type | ×1 | ×2 | Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures. | `src/frontend/lib/factory-answers/answers.ts:1036` |
| [`ToolInputShare`](factory-answers/answers.ts.md#interface-ToolInputShare) | type | ×1 | ×2 | Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first. | `src/frontend/lib/factory-answers/answers.ts:1023` |
| [`TypeTotal`](factory-answers/answers.ts.md#interface-TypeTotal) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:1462` |
| [`Unknown`](factory-answers/answers.ts.md#interface-Unknown) | interface | ×1 | ×1 | Data a derivation could not know; `why`: one line. | `src/frontend/lib/factory-answers/answers.ts:1351-1355` |
| [`UsageSum`](factory-answers/answers.ts.md#interface-UsageSum) | type | ×1 | ×1 | `MachineUsage` of several launches or commands: CPU fields summed over the known, peaks the highest known, each null… | `src/frontend/lib/factory-answers/answers.ts:1139` |
| [`WAVES_LIST_FULL_PARTS`](factory-answers/answers.ts.md#interface-WAVES_LIST_FULL_PARTS) | constant | ×1 | ×1 | The parts of the full answer, which a call without `parts` gets. | `src/frontend/lib/factory-answers/answers.ts:1448` |
| [`WaveComparison`](factory-answers/answers.ts.md#interface-WaveComparison) | type | ×1 | ×1 | The merged waves before and after a time or a release; each side holds the group of all its waves first, then one per… | `src/frontend/lib/factory-answers/answers.ts:1278-1285` |
| [`WaveListRow`](factory-answers/answers.ts.md#interface-WaveListRow) | type | ×1 | ×1 | A wave as one line of a listing: the fields of its `WaveView` that need no text of its work. The optional ones are… | `src/frontend/lib/factory-answers/answers.ts:1435-1440` |
| [`WaveMeasures`](factory-answers/answers.ts.md#interface-WaveMeasures) | type | ×1 | ×1 | What one wave took and cost, apart from its waiting for earlier waves (contract insights-comparison). | `src/frontend/lib/factory-answers/answers.ts:1233-1261` |
| [`WaveReview`](factory-answers/answers.ts.md#interface-WaveReview) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:495-513` |
| [`WaveStage`](factory-answers/answers.ts.md#interface-WaveStage) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:436` |
| [`WaveState`](factory-answers/answers.ts.md#interface-WaveState) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:706` |
| [`WaveTable`](factory-answers/answers.ts.md#interface-WaveTable) | interface | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:907-919` |
| [`WaveTableRow`](factory-answers/answers.ts.md#interface-WaveTableRow) | interface | ×1 | ×5 | One agent of a wave. | `src/frontend/lib/factory-answers/answers.ts:870-890` |
| [`WavesListAnswer`](factory-answers/answers.ts.md#interface-WavesListAnswer) | type | ×1 | ×1 | The answer of `waves.list`. | `src/frontend/lib/factory-answers/answers.ts:1433` |
| [`WavesListParts`](factory-answers/answers.ts.md#interface-WavesListParts) | type | ×1 | ×1 | Every part a `waves.list` call can name in `parts`: those of the full answer and three short ones. | `src/frontend/lib/factory-answers/answers.ts:1445` |
| [`WorkAction`](factory-answers/generated-answers.ts.md#interface-WorkAction) | re-export | ×1 | ×2 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkAction`](factory-answers/generated-answers.ts.md#interface-WorkAction) | type | ×1 | ×2 | What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no… | `src/frontend/lib/factory-answers/generated-answers.ts:214` |
| [`WorkLink`](factory-answers/generated-answers.ts.md#interface-WorkLink) | re-export | ×1 | ×1 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkLink`](factory-answers/generated-answers.ts.md#interface-WorkLink) | type | ×1 | ×1 | `fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its… | `src/frontend/lib/factory-answers/generated-answers.ts:207-211` |
| [`WorkState`](factory-answers/generated-answers.ts.md#interface-WorkState) | re-export | ×1 | ×6 | from src/frontend/lib/factory-answers/generated-answers.ts | `src/frontend/lib/factory-answers/answers.ts:16` |
| [`WorkState`](factory-answers/generated-answers.ts.md#interface-WorkState) | type | ×1 | ×6 | draft: a plan the owner has not approved. parked: such a plan set aside by the owner. waiting: starts by itself once… | `src/frontend/lib/factory-answers/generated-answers.ts:189` |
| [`orchestratorText`](factory-answers/detail-text.ts.md#interface-orchestratorText) | function | ×1 | ×1 | The contracts an orchestrator wrote, the tasks it wrote and the questions it was asked with its answers. | `src/frontend/lib/factory-answers/detail-text.ts:52-58` |
| [`planStageText`](factory-answers/detail-text.ts.md#interface-planStageText) | function | ×1 | ×1 | The plan's stage in one line. | `src/frontend/lib/factory-answers/detail-text.ts:61-65` |
| [`reviewsText`](factory-answers/detail-text.ts.md#interface-reviewsText) | function | ×1 | ×1 | A wave's task reviews, then its own passes, each in the given order. | `src/frontend/lib/factory-answers/detail-text.ts:44-49` |
| [`section`](factory-answers/detail-text.ts.md#interface-section) | function | ×1 | ×1 |  | `src/frontend/lib/factory-answers/detail-text.ts:20-22` |
| [`taskText`](factory-answers/detail-text.ts.md#interface-taskText) | function | ×1 | ×1 | A task's brief, final message and open question, then what was said to and by its agent, oldest first: every message to… | `src/frontend/lib/factory-answers/detail-text.ts:116-130` |

**`AgentType`** · `src/frontend/lib/factory-answers/answers.ts:786` · type · ×11 files · ×25 uses

```ts
export type AgentType
```

**`WorkGraph`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×10 files · ×17 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](factory-answers/generated-answers.ts.md#interface-WorkGraph)

**`WorkGraph`** · `src/frontend/lib/factory-answers/generated-answers.ts:248-250` · type · ×10 files · ×17 uses

```ts
export type WorkGraph
```

**`BrainstormSettledPlan`** · `src/frontend/lib/factory-answers/answers.ts:1399-1410` · type · ×5 files · ×6 uses

```ts
export type BrainstormSettledPlan
```

An ended plan as its closed row shows it.

**`WorkNode`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×5 files · ×46 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](factory-answers/generated-answers.ts.md#interface-WorkNode)

**`WorkNode`** · `src/frontend/lib/factory-answers/generated-answers.ts:222-246` · type · ×5 files · ×46 uses

```ts
export type WorkNode
```

**`Tier`** · `src/frontend/lib/factory-answers/answers.ts:206` · type · ×4 files · ×5 uses

```ts
export type Tier
```

**`AgentRow`** · `src/frontend/lib/factory-answers/answers.ts:1357-1373` · interface · ×3 files · ×7 uses

```ts
export interface AgentRow extends AgentRun
```

One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it.

**`BrainstormRecordName`** · `src/frontend/lib/factory-answers/answers.ts:713` · type · ×3 files · ×14 uses

```ts
export type BrainstormRecordName
```

**`ConfigForm`** · `src/frontend/lib/factory-answers/answers.ts:1723-1741` · interface · ×3 files · ×5 uses

```ts
export interface ConfigForm
```

**`FormChange`** · `src/frontend/lib/factory-answers/answers.ts:1717-1721` · interface · ×3 files · ×2 uses

```ts
export interface FormChange
```

One changed value: `yaml` is a section's text, `value` any other; neither or null takes the key out of the file.

**`MapAgentView`** · `src/frontend/lib/factory-answers/answers.ts:1677-1685` · interface · ×3 files · ×7 uses

```ts
export interface MapAgentView
```

`note` only when the map cannot be read: then `parts` is empty.

**`MapViewRole`** · `src/frontend/lib/factory-answers/answers.ts:1671` · type · ×3 files · ×9 uses

```ts
export type MapViewRole
```

**`SessionLanding`** · `src/frontend/lib/factory-answers/answers.ts:1692` · type · ×3 files · ×4 uses

```ts
export type SessionLanding
```

One merge a session brought about, of `repos.landings`.
- `at`: ISO time of the merge; `text`: its changelog entry in Markdown
- `wave`: null for work of the session itself

**`ShownField`** · `src/frontend/lib/factory-answers/answers.ts:1714` · type · ×3 files · ×7 uses

```ts
export type ShownField
```

One field: where it stands in the file, how it is shown and what holds while it is not set (null: nothing).

**`WavesListPart`** · `src/frontend/lib/factory-answers/answers.ts:1446` · type · ×3 files · ×5 uses

```ts
export type WavesListPart
```

**`BrainstormItem`** · `src/frontend/lib/factory-answers/answers.ts:21` · type · ×2 files · ×2 uses

```ts
export type BrainstormItem
```

A brainstorm record's item as memory-store stores it: its record's fields beside these.

**`COMMIT_TITLE_RE`** · `src/frontend/lib/factory-answers/answers.ts:718` · constant · ×2 files · ×2 uses

```ts
export const COMMIT_TITLE_RE
```

A conventional commit subject: the form the title of a task or wave must have.

**`CONTEXT_PART_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:981` · constant · ×2 files · ×3 uses

```ts
export const CONTEXT_PART_KINDS
```

Every kind of part in an agent's first context.

**`FactoryActionName`** · `src/frontend/lib/factory-answers/action-names.ts:2-85` · type · ×2 files · ×2 uses

```ts
export type FactoryActionName
```

Generated by scripts/sync-factory-answers.sh from `factory actions --json`: do not edit, rerun the script.

**`FiveNumbers`** · `src/frontend/lib/factory-answers/answers.ts:946` · type · ×2 files · ×2 uses

```ts
export type FiveNumbers
```

Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default).

**`GraphCommit`** · `src/frontend/lib/factory-answers/answers.ts:768` · type · ×2 files · ×3 uses

```ts
export type GraphCommit
```

A merged task's commit: git's short hash and its subject line.

**`GraphTokens`** · `src/frontend/lib/factory-answers/answers.ts:764` · type · ×2 files · ×2 uses

```ts
export type GraphTokens
```

`input` the uncached input: the four never overlap.

**`HandOverCounts`** · `src/frontend/lib/factory-answers/answers.ts:967-979` · type · ×2 files · ×4 uses

```ts
export type HandOverCounts
```

The hand-overs of one role on one path (contract hand-over-figures); null: the stored data cannot tell.

**`InsightSummary`** · `src/frontend/lib/factory-answers/answers.ts:1216-1231` · type · ×2 files · ×4 uses

```ts
export type InsightSummary
```

What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`.

**`MapViewPart`** · `src/frontend/lib/factory-answers/answers.ts:1675` · type · ×2 files · ×5 uses

```ts
export type MapViewPart
```

One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always part.

**`OrchestratorView`** · `src/frontend/lib/factory-answers/answers.ts:1378-1395` · interface · ×2 files · ×2 uses

```ts
export interface OrchestratorView
```

A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of
writing. `context`: the tokens its session holds now.

**`RUNTIME_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:1005` · constant · ×2 files · ×2 uses

```ts
export const RUNTIME_PARTS
```

A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`.

**`RoleContext`** · `src/frontend/lib/factory-answers/answers.ts:997-1002` · type · ×2 files · ×4 uses

```ts
export type RoleContext
```

Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no launch recorded in scope.

**`RoleInsight`** · `src/frontend/lib/factory-answers/answers.ts:952-965` · interface · ×2 files · ×3 uses

```ts
export interface RoleInsight
```

One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a separate total.

**`RoleSum`** · `src/frontend/lib/factory-answers/answers.ts:892-897` · interface · ×2 files · ×3 uses

```ts
export interface RoleSum
```

Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and `cost` as `sumKnown`.

**`RuntimeBreakdown`** · `src/frontend/lib/factory-answers/answers.ts:1009-1015` · type · ×2 files · ×4 uses

```ts
export type RuntimeBreakdown
```

**`SpecificationOutcome`** · `src/frontend/lib/factory-answers/answers.ts:1059-1065` · type · ×2 files · ×5 uses

```ts
export type SpecificationOutcome
```

A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null while a wave runs.

**`TIERS`** · `src/frontend/lib/factory-answers/answers.ts:205` · constant · ×2 files · ×2 uses

```ts
export const TIERS
```

The model tiers a project names, the least capable first; `roles` say which role runs on which. `cheap` is no agent's: gigachad runs small one-shot chores on it.

**`Usage`** · `src/frontend/lib/factory-answers/answers.ts:219` · type · ×2 files · ×2 uses

```ts
export type Usage
```

Tokens and cost (dollars) of model calls; `input` is uncached input tokens.

**`WaveView`** · `src/frontend/lib/factory-answers/answers.ts:551-608` · interface · ×2 files · ×3 uses

```ts
export interface WaveView extends Omit<WaveDeclaration, "overrides" | "after" | "isQueued" | "base" | "contracts">
```

A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks.

**`WorkKind`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](factory-answers/generated-answers.ts.md#interface-WorkKind)

**`WorkKind`** · `src/frontend/lib/factory-answers/generated-answers.ts:178` · type · ×2 files · ×3 uses

```ts
export type WorkKind
```

**`commitTitleFaults`** · `src/frontend/lib/factory-answers/answers.ts:754-758` · function · ×2 files · ×2 uses

```ts
export function commitTitleFaults(title: string): string[]
```

Every fault of a commit title, [] for none.

**`AgentLaunch`** · `src/frontend/lib/factory-answers/answers.ts:43-49` · interface · ×1 files · ×1 uses

```ts
export interface AgentLaunch
```

One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed.

**`ArchitectView`** · `src/frontend/lib/factory-answers/answers.ts:663-673` · interface · ×1 files · ×1 uses

```ts
export interface ArchitectView
```

The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file;
`time` (ms) null: an interrupted turn has none to end at.

**`BrainstormAnswer`** · `src/frontend/lib/factory-answers/answers.ts:1397` · type · ×1 files · ×2 uses

```ts
export type BrainstormAnswer
```

The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs, its relation graph and the work of its plans.

**`BrainstormDetails`** · `src/frontend/lib/factory-answers/answers.ts:1420-1424` · type · ×1 files · ×1 uses

```ts
export type BrainstormDetails
```

The answer of `brainstorm.details`; an id asked for that is unknown, or no ended plan, is left out.

**`BrainstormLog`** · `src/frontend/lib/factory-answers/answers.ts:759` · type · ×1 files · ×1 uses

```ts
export type BrainstormLog
```

**`BrainstormPlanPart`** · `src/frontend/lib/factory-answers/answers.ts:1418` · type · ×1 files · ×1 uses

```ts
export type BrainstormPlanPart
```

What hangs under one ended plan: its waves, tasks, agents, points and feedback, each list in the order of the whole answer.

**`ComparedGroup`** · `src/frontend/lib/factory-answers/answers.ts:1263-1276` · type · ×1 files · ×1 uses

```ts
export type ComparedGroup
```

The figures of the waves whose coders ran on `coderModels`; null: all waves of the side.

**`ContextPartKind`** · `src/frontend/lib/factory-answers/answers.ts:982` · type · ×1 files · ×1 uses

```ts
export type ContextPartKind
```

**`ErrorLog`** · `src/frontend/lib/factory-answers/answers.ts:1051-1056` · type · ×1 files · ×3 uses

```ts
export type ErrorLog
```

Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider` them per provider ("unknown" for null).

**`GATE_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:984` · constant · ×1 files · ×1 uses

```ts
export const GATE_KINDS
```

`merge_batch`: one run for several merges of the queue, recorded for the merge that ran it.

**`GateKind`** · `src/frontend/lib/factory-answers/answers.ts:985` · type · ×1 files · ×1 uses

```ts
export type GateKind
```

**`GateTime`** · `src/frontend/lib/factory-answers/answers.ts:1008` · type · ×1 files · ×1 uses

```ts
export type GateTime
```

Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those killed or on a broken environment.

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

**`GraphNodeKind`** · `src/frontend/lib/factory-answers/answers.ts:761` · type · ×1 files · ×2 uses

```ts
export type GraphNodeKind
```

**`GraphSpan`** · `src/frontend/lib/factory-answers/answers.ts:766` · type · ×1 files · ×2 uses

```ts
export type GraphSpan
```

ISO times; `end` null while it runs or does not rest, never earlier than `start`.

**`InsightFinding`** · `src/frontend/lib/factory-answers/answers.ts:1212` · type · ×1 files · ×2 uses

```ts
export type InsightFinding
```

One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline; `note`: within the recent waves.

**`InsightLane`** · `src/frontend/lib/factory-answers/answers.ts:1067` · type · ×1 files · ×6 uses

```ts
export type InsightLane
```

One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown.

**`InsightOutlier`** · `src/frontend/lib/factory-answers/answers.ts:950` · type · ×1 files · ×4 uses

```ts
export type InsightOutlier
```

An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `<type>:<id>` handle. Never on cost.

**`Insights`** · `src/frontend/lib/factory-answers/answers.ts:1304-1349` · interface · ×1 files · ×1 uses

```ts
export interface Insights
```

The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave, `trend` only for all.

**`MODEL_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:207` · constant · ×1 files · ×1 uses

```ts
export const MODEL_ROLES
```

**`MachineInsight`** · `src/frontend/lib/factory-answers/answers.ts:1156-1172` · type · ×1 files · ×1 uses

```ts
export type MachineInsight
```

**`MachineUsage`** · `src/frontend/lib/factory-answers/answers.ts:1073-1080` · type · ×1 files · ×1 uses

```ts
export type MachineUsage
```

Every figure is null when it could not be measured.

**`OrchestrationOverhead`** · `src/frontend/lib/factory-answers/answers.ts:1026-1029` · type · ×1 files · ×2 uses

```ts
export type OrchestrationOverhead
```

Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to its first task's start.

**`PROVIDER_EVENT_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:986` · constant · ×1 files · ×1 uses

```ts
export const PROVIDER_EVENT_KINDS
```

**`ParallelismInsight`** · `src/frontend/lib/factory-answers/answers.ts:1033` · type · ×1 files · ×2 uses

```ts
export type ParallelismInsight
```

**`PlanAnswer`** · `src/frontend/lib/factory-answers/answers.ts:708` · type · ×1 files · ×2 uses

```ts
export type PlanAnswer
```

The answer of `plans.get`. `standing`: where the whole plan stands over all its repositories, as its node in `BrainstormAnswer.work` says; `stage` is this store's alone.

**`PlanView`** · `src/frontend/lib/factory-answers/answers.ts:651-658` · interface · ×1 files · ×1 uses

```ts
export interface PlanView
```

A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.
`usage`: `runsUsage` of its agents, cost in dollars; null: none known.

**`Promotion`** · `src/frontend/lib/factory-answers/answers.ts:401-414` · interface · ×1 files · ×1 uses

```ts
export interface Promotion
```

A promotion of the release to its repository's master head (`release.promote`).

**`ProviderEventKind`** · `src/frontend/lib/factory-answers/answers.ts:987` · type · ×1 files · ×1 uses

```ts
export type ProviderEventKind
```

**`RATE_LIMIT_WAIT_REASON`** · `src/frontend/lib/factory-answers/answers.ts:167` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_WAIT_REASON
```

Starts the reason of a `running` task whose coder waits for the provider's rate limit; the time it goes on follows.

**`ReleaseStatus`** · `src/frontend/lib/factory-answers/answers.ts:416-432` · interface · ×1 files · ×1 uses

```ts
export interface ReleaseStatus
```

`release.status`.

**`ResolvedSettings`** · `src/frontend/lib/factory-answers/answers.ts:215` · type · ×1 files · ×1 uses

```ts
export type ResolvedSettings
```

A repository's stored settings over the factory's defaults.

**`RoleWaiting`** · `src/frontend/lib/factory-answers/answers.ts:1041` · type · ×1 files · ×3 uses

```ts
export type RoleWaiting
```

waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first.

**`Roles`** · `src/frontend/lib/factory-answers/answers.ts:210` · type · ×1 files · ×1 uses

```ts
export type Roles
```

**`RoundTrigger`** · `src/frontend/lib/factory-answers/answers.ts:790` · type · ×1 files · ×1 uses

```ts
export type RoundTrigger
```

**`ScoutAnswer`** · `src/frontend/lib/factory-answers/answers.ts:300` · type · ×1 files · ×2 uses

```ts
export type ScoutAnswer
```

The answer of `scouts.get`.

**`ScoutView`** · `src/frontend/lib/factory-answers/answers.ts:263-298` · interface · ×1 files · ×1 uses

```ts
export interface ScoutView
```

A scout as clients see it. `running`: its runner lives. `interrupted`: not final, its runner gone.

**`SessionFigures`** · `src/frontend/lib/factory-answers/answers.ts:799-820` · interface · ×1 files · ×1 uses

```ts
export interface SessionFigures
```

What an agent's session files give, summed over its sessions.

**`Settings`** · `src/frontend/lib/factory-answers/answers.ts:31-41` · interface · ×1 files · ×1 uses

```ts
export interface Settings
```

**`SettingsSource`** · `src/frontend/lib/factory-answers/answers.ts:217` · type · ×1 files · ×1 uses

```ts
export type SettingsSource
```

Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch.

**`Spread`** · `src/frontend/lib/factory-answers/answers.ts:1118` · type · ×1 files · ×1 uses

```ts
export type Spread
```

Median and 95th percentile of the known values (linear interpolation, as `FiveNumbers`); null without one.

**`StandstillFigure`** · `src/frontend/lib/factory-answers/answers.ts:1287-1294` · type · ×1 files · ×5 uses

```ts
export type StandstillFigure
```

The standstills of a plan ("" without one) by one cause that began in one week; `ms`: summed.

**`StandstillInsight`** · `src/frontend/lib/factory-answers/answers.ts:1296-1302` · type · ×1 files · ×1 uses

```ts
export type StandstillInsight
```

How often and how long waves stood still: stretches of at least 5 minutes in which nothing of a wave ran, nobody was asked and it waited for no other wave.

**`State`** · `src/frontend/lib/factory-answers/answers.ts:30` · type · ×1 files · ×1 uses

```ts
export type State
```

`waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
verdict comes as `/factory reviewed`.

**`StoredSettings`** · `src/frontend/lib/factory-answers/answers.ts:212` · type · ×1 files · ×1 uses

```ts
export type StoredSettings
```

Settings as stored or given: every key optional.

**`SummaryWave`** · `src/frontend/lib/factory-answers/answers.ts:1210` · type · ×1 files · ×1 uses

```ts
export type SummaryWave
```

A wave a finding or the costliest list names; `figure`: its own figure in words.

**`TASK_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:202` · constant · ×1 files · ×1 uses

```ts
export const TASK_ROLES
```

Which system prompt a task's agent starts with; absent: coder.

**`TaskActionName`** · `src/frontend/lib/factory-answers/answers.ts:311` · type · ×1 files · ×1 uses

```ts
export type TaskActionName
```

**`TaskListRow`** · `src/frontend/lib/factory-answers/answers.ts:393-396` · type · ×1 files · ×1 uses

```ts
export type TaskListRow
```

A task as a row of `tasks.list` with `rows`: the fields a list shows, each equal to the same field of `ListedTask`.

**`TaskTime`** · `src/frontend/lib/factory-answers/answers.ts:1191-1208` · type · ×1 files · ×1 uses

```ts
export type TaskTime
```

Where a task's time went, ms, each null when its source recorded nothing; the parts need not sum to its duration.

**`TaskView`** · `src/frontend/lib/factory-answers/answers.ts:313-389` · interface · ×1 files · ×1 uses

```ts
export interface TaskView
```

A task as every client sees it. `running`: a live runner holds the task, or its launch is under way.

**`TimelineData`** · `src/frontend/lib/factory-answers/answers.ts:178-188` · interface · ×1 files · ×1 uses

```ts
export interface TimelineData
```

`coder` and `user`: the text of a message; the others carry the `factory-*` entry's data unchanged.

**`TimelineEntry`** · `src/frontend/lib/factory-answers/answers.ts:191` · type · ×1 files · ×1 uses

```ts
export type TimelineEntry
```

One entry of `tasks.timeline`, discriminated on `kind`.

**`TimelineKind`** · `src/frontend/lib/factory-answers/answers.ts:189` · type · ×1 files · ×1 uses

```ts
export type TimelineKind
```

**`ToolFailures`** · `src/frontend/lib/factory-answers/answers.ts:1036` · type · ×1 files · ×2 uses

```ts
export type ToolFailures
```

Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures.

**`ToolInputShare`** · `src/frontend/lib/factory-answers/answers.ts:1023` · type · ×1 files · ×2 uses

```ts
export type ToolInputShare
```

Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first.

**`TypeTotal`** · `src/frontend/lib/factory-answers/answers.ts:1462` · type · ×1 files · ×1 uses

```ts
export type TypeTotal
```

**`Unknown`** · `src/frontend/lib/factory-answers/answers.ts:1351-1355` · interface · ×1 files · ×1 uses

```ts
export interface Unknown
```

Data a derivation could not know; `why`: one line.

**`UsageSum`** · `src/frontend/lib/factory-answers/answers.ts:1139` · type · ×1 files · ×1 uses

```ts
export type UsageSum
```

`MachineUsage` of several launches or commands: CPU fields summed over the known, peaks the highest known, each null when none is known.

**`WAVES_LIST_FULL_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:1448` · constant · ×1 files · ×1 uses

```ts
export const WAVES_LIST_FULL_PARTS
```

The parts of the full answer, which a call without `parts` gets.

**`WaveComparison`** · `src/frontend/lib/factory-answers/answers.ts:1278-1285` · type · ×1 files · ×1 uses

```ts
export type WaveComparison
```

The merged waves before and after a time or a release; each side holds the group of all its waves first, then one per set of coder models.

**`WaveListRow`** · `src/frontend/lib/factory-answers/answers.ts:1435-1440` · type · ×1 files · ×1 uses

```ts
export type WaveListRow
```

A wave as one line of a listing: the fields of its `WaveView` that need no text of its work. The optional ones are absent in the answer of a release before them.

**`WaveMeasures`** · `src/frontend/lib/factory-answers/answers.ts:1233-1261` · type · ×1 files · ×1 uses

```ts
export type WaveMeasures
```

What one wave took and cost, apart from its waiting for earlier waves (contract insights-comparison).

**`WaveReview`** · `src/frontend/lib/factory-answers/answers.ts:495-513` · type · ×1 files · ×1 uses

```ts
export type WaveReview
```

**`WaveStage`** · `src/frontend/lib/factory-answers/answers.ts:436` · type · ×1 files · ×1 uses

```ts
export type WaveStage
```

**`WaveState`** · `src/frontend/lib/factory-answers/answers.ts:706` · type · ×1 files · ×1 uses

```ts
export type WaveState
```

**`WaveTable`** · `src/frontend/lib/factory-answers/answers.ts:907-919` · interface · ×1 files · ×3 uses

```ts
export interface WaveTable
```

**`WaveTableRow`** · `src/frontend/lib/factory-answers/answers.ts:870-890` · interface · ×1 files · ×5 uses

```ts
export interface WaveTableRow
```

One agent of a wave.

**`WavesListAnswer`** · `src/frontend/lib/factory-answers/answers.ts:1433` · type · ×1 files · ×1 uses

```ts
export type WavesListAnswer
```

The answer of `waves.list`.
- `brainstormRef`: the brainstorm of the session `origin`; null without a brainstorm session's `origin`
- `brainstorm`: what `brainstormRef` names, in full; null with it, and in a `brief` answer
- `workspaces`: the open workspaces of the listing's repository, every open one without a repository
- `unknown`: each agent whose usage is unknown, each ended wave whose record could not be computed and each wave this
  release cannot read, which the answer leaves out; empty when all is known

**`WavesListParts`** · `src/frontend/lib/factory-answers/answers.ts:1445` · type · ×1 files · ×1 uses

```ts
export type WavesListParts
```

Every part a `waves.list` call can name in `parts`: those of the full answer and three short ones.
- `waveRows`: `waves` as rows; `activeAgents`: the active ones of `agents.rows`; `cost`: the cost of the session's runs in dollars, unrounded, null while none is known

**`WorkAction`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](factory-answers/generated-answers.ts.md#interface-WorkAction)

**`WorkAction`** · `src/frontend/lib/factory-answers/generated-answers.ts:214` · type · ×1 files · ×2 uses

```ts
export type WorkAction
```

What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no node offers it.

**`WorkLink`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](factory-answers/generated-answers.ts.md#interface-WorkLink)

**`WorkLink`** · `src/frontend/lib/factory-answers/generated-answers.ts:207-211` · type · ×1 files · ×1 uses

```ts
export type WorkLink
```

`fulfilled`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its merge).
`reason`: the text stored with the link between the goals; null without one and for tasks.

**`WorkState`** · `src/frontend/lib/factory-answers/answers.ts:16` · re-export · ×1 files · ×6 uses

Defined in [`src/frontend/lib/factory-answers/generated-answers.ts`](factory-answers/generated-answers.ts.md#interface-WorkState)

**`WorkState`** · `src/frontend/lib/factory-answers/generated-answers.ts:189` · type · ×1 files · ×6 uses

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

**`orchestratorText`** · `src/frontend/lib/factory-answers/detail-text.ts:52-58` · function · ×1 files · ×1 uses

```ts
export function orchestratorText({ contracts, tasks, questions }: Pick<OrchestratorView, "contracts" | "tasks" | "questions">): string
```

The contracts an orchestrator wrote, the tasks it wrote and the questions it was asked with its answers.

**`planStageText`** · `src/frontend/lib/factory-answers/detail-text.ts:61-65` · function · ×1 files · ×1 uses

```ts
export function planStageText({ stage, landed, landingFailure }: Pick<PlanStageFields, "stage" | "landed" | "landingFailure">): string
```

The plan's stage in one line.

**`reviewsText`** · `src/frontend/lib/factory-answers/detail-text.ts:44-49` · function · ×1 files · ×1 uses

```ts
export function reviewsText(taskReviews: readonly (WaveReview & { key: string })[], waveReviews: readonly WaveReview[]): string
```

A wave's task reviews, then its own passes, each in the given order.

**`section`** · `src/frontend/lib/factory-answers/detail-text.ts:20-22` · function · ×1 files · ×1 uses

```ts
export function section(title: string, items: readonly string[], separator = "\n\n"): string
```

**`taskText`** · `src/frontend/lib/factory-answers/detail-text.ts:116-130` · function · ×1 files · ×1 uses

```ts
export function taskText(task: {
  entries: readonly ShownEntry[];
  role: TaskRole;
  /** Null while the task is unfinished. */
  finalMessage: string | null;
  openQuestion: string | null;
}): string
```

A task's brief, final message and open question, then what was said to and by its agent, oldest first: every message
to it but the request (`→`), its questions and the message that ended each of its turns (`←`), each failed gate and
each rejecting review (`→`).
