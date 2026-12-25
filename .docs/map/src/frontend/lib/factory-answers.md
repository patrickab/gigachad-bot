# `src/frontend/lib/factory-answers`

The frontend's local copy of what the agent factory accepts and answers: its actions, answer types and sample data.

The agent factory runs coding agents in the background and lives in a package of its own. This copy lets the app's factory and agent views type and check the factory's data, and check a task title before a start, without depending on that package. A sync script copies the answer types and samples from the installed factory release and names that release's commit in their first line; a copy taken by hand from the package in the same commit says so there instead. The samples are typed against the types, so one that no longer fits fails the type check. Each versioned answer has its version number here; the frontend compares the version an answer carries with its own table in `src/frontend/lib/domain/factoryAnswers.ts` instead.

## Boundaries

- The answer types and samples change in packages/agent-factory first and are copied from there; scripts/sync-factory-answers.sh overwrites them from the installed release, so a line missing from that release is lost
- Must not import anything from outside the directory: the types have to check without Bun, Node or Pi types
- Describes the factory's behaviour and does not define it: changing a file here changes nothing the factory accepts or answers

## Where to change

- Look up why the factory refuses a call that fits its parameter schema: `src/frontend/lib/factory-answers/actions.json`
- Find out what a field of a factory answer means and when it is null: `src/frontend/lib/factory-answers/answers.ts`

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`actions.json`](factory-answers/actions.json.md)           | Catalogue of the actions one agent factory version accepts: what each does, its parameters and whether it changes state |
| [`answer-samples.ts`](factory-answers/answer-samples.ts.md) | Generated example of each versioned agent-factory answer, type-checked against the copied answer types. |
| [`answers.ts`](factory-answers/answers.ts.md)               | Generated copy of the agent factory's answer types: the shape of the published factory answers the frontend reads. |

## Imported by

- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/mobile/new/`](../features/mobile/new.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/pi/planGraph/`](../features/pi/planGraph.md)
- [`src/frontend/lib/client/state/`](client/state.md)
- [`src/frontend/lib/domain/`](domain.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentType`](factory-answers/answers.ts.md#interface-AgentType) | type | ×10 | ×24 |  | `src/frontend/lib/factory-answers/answers.ts:416` |
| [`WorkGraph`](factory-answers/answers.ts.md#interface-WorkGraph) | type | ×10 | ×16 |  | `src/frontend/lib/factory-answers/answers.ts:412` |
| [`WorkNode`](factory-answers/answers.ts.md#interface-WorkNode) | type | ×5 | ×56 |  | `src/frontend/lib/factory-answers/answers.ts:394-411` |
| [`Tier`](factory-answers/answers.ts.md#interface-Tier) | type | ×4 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:97` |
| [`AgentRow`](factory-answers/answers.ts.md#interface-AgentRow) | interface | ×3 | ×6 | One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it. | `src/frontend/lib/factory-answers/answers.ts:893-909` |
| [`BrainstormRecordName`](factory-answers/answers.ts.md#interface-BrainstormRecordName) | type | ×3 | ×15 |  | `src/frontend/lib/factory-answers/answers.ts:355` |
| [`MapAgentView`](factory-answers/answers.ts.md#interface-MapAgentView) | interface | ×3 | ×6 | `note` only when the map cannot be read: then `parts` is empty. | `src/frontend/lib/factory-answers/answers.ts:1119-1127` |
| [`WavesListPart`](factory-answers/answers.ts.md#interface-WavesListPart) | type | ×3 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:948` |
| [`AgentLaunch`](factory-answers/answers.ts.md#interface-AgentLaunch) | interface | ×2 | ×2 | One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed. | `src/frontend/lib/factory-answers/answers.ts:37-43` |
| [`BrainstormAnswer`](factory-answers/answers.ts.md#interface-BrainstormAnswer) | type | ×2 | ×4 | The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs, its relation graph and the… | `src/frontend/lib/factory-answers/answers.ts:933` |
| [`BrainstormItem`](factory-answers/answers.ts.md#interface-BrainstormItem) | type | ×2 | ×2 | A brainstorm record's item as memory-store stores it: its record's fields beside these. | `src/frontend/lib/factory-answers/answers.ts:14` |
| [`COMMIT_TITLE_RE`](factory-answers/answers.ts.md#interface-COMMIT_TITLE_RE) | constant | ×2 | ×2 | A conventional commit subject: the form the title of a task or wave must have. | `src/frontend/lib/factory-answers/answers.ts:91` |
| [`CONTEXT_PART_KINDS`](factory-answers/answers.ts.md#interface-CONTEXT_PART_KINDS) | constant | ×2 | ×3 | Every kind of part in an agent's first context. | `src/frontend/lib/factory-answers/answers.ts:597` |
| [`FiveNumbers`](factory-answers/answers.ts.md#interface-FiveNumbers) | type | ×2 | ×2 | Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default). | `src/frontend/lib/factory-answers/answers.ts:576` |
| [`GraphCommit`](factory-answers/answers.ts.md#interface-GraphCommit) | type | ×2 | ×3 | A merged task's commit: git's short hash and its subject line. | `src/frontend/lib/factory-answers/answers.ts:365` |
| [`InsightSummary`](factory-answers/answers.ts.md#interface-InsightSummary) | type | ×2 | ×4 | What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`. | `src/frontend/lib/factory-answers/answers.ts:830-845` |
| [`Insights`](factory-answers/answers.ts.md#interface-Insights) | interface | ×2 | ×7 | The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave,… | `src/frontend/lib/factory-answers/answers.ts:847-885` |
| [`MapViewPart`](factory-answers/answers.ts.md#interface-MapViewPart) | type | ×2 | ×5 | One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always… | `src/frontend/lib/factory-answers/answers.ts:1117` |
| [`MapViewRole`](factory-answers/answers.ts.md#interface-MapViewRole) | type | ×2 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:1113` |
| [`OrchestratorView`](factory-answers/answers.ts.md#interface-OrchestratorView) | interface | ×2 | ×2 | A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of… | `src/frontend/lib/factory-answers/answers.ts:914-931` |
| [`RUNTIME_PARTS`](factory-answers/answers.ts.md#interface-RUNTIME_PARTS) | constant | ×2 | ×2 | A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`. | `src/frontend/lib/factory-answers/answers.ts:621` |
| [`RoleContext`](factory-answers/answers.ts.md#interface-RoleContext) | type | ×2 | ×4 | Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no… | `src/frontend/lib/factory-answers/answers.ts:613-618` |
| [`RoleInsight`](factory-answers/answers.ts.md#interface-RoleInsight) | interface | ×2 | ×3 | One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a… | `src/frontend/lib/factory-answers/answers.ts:582-595` |
| [`RoleSum`](factory-answers/answers.ts.md#interface-RoleSum) | interface | ×2 | ×3 | Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and… | `src/frontend/lib/factory-answers/answers.ts:522-527` |
| [`RuntimeBreakdown`](factory-answers/answers.ts.md#interface-RuntimeBreakdown) | type | ×2 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:625-631` |
| [`SpecificationOutcome`](factory-answers/answers.ts.md#interface-SpecificationOutcome) | type | ×2 | ×8 | A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null… | `src/frontend/lib/factory-answers/answers.ts:675-681` |
| [`TIERS`](factory-answers/answers.ts.md#interface-TIERS) | constant | ×2 | ×2 | The model tiers a project names; `roles` say which role runs on which. | `src/frontend/lib/factory-answers/answers.ts:96` |
| [`Usage`](factory-answers/answers.ts.md#interface-Usage) | type | ×2 | ×2 | Tokens and cost (dollars) of model calls; `input` is uncached input tokens. | `src/frontend/lib/factory-answers/answers.ts:107` |
| [`WaveListRow`](factory-answers/answers.ts.md#interface-WaveListRow) | type | ×2 | ×2 | A wave as one line of a listing: the fields of its `WaveView` that need no text of its work. | `src/frontend/lib/factory-answers/answers.ts:942` |
| [`WaveView`](factory-answers/answers.ts.md#interface-WaveView) | interface | ×2 | ×3 | A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks. | `src/frontend/lib/factory-answers/answers.ts:209-262` |
| [`WorkKind`](factory-answers/answers.ts.md#interface-WorkKind) | type | ×2 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:380` |
| [`WorkLink`](factory-answers/answers.ts.md#interface-WorkLink) | type | ×2 | ×3 | `fulfilled`: the dependency no longer holds the node back. `reason`: the text stored with a plan's link; null without… | `src/frontend/lib/factory-answers/answers.ts:391` |
| [`ArchitectView`](factory-answers/answers.ts.md#interface-ArchitectView) | interface | ×1 | ×1 | The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file; `time`… | `src/frontend/lib/factory-answers/answers.ts:317-327` |
| [`BrainstormGraph`](factory-answers/answers.ts.md#interface-BrainstormGraph) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:379` |
| [`BrainstormLog`](factory-answers/answers.ts.md#interface-BrainstormLog) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:356` |
| [`ContextPartKind`](factory-answers/answers.ts.md#interface-ContextPartKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:598` |
| [`ErrorLog`](factory-answers/answers.ts.md#interface-ErrorLog) | type | ×1 | ×3 | Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider`… | `src/frontend/lib/factory-answers/answers.ts:667-672` |
| [`FactoryTree`](factory-answers/answers.ts.md#interface-FactoryTree) | interface | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:1006-1013` |
| [`GATE_KINDS`](factory-answers/answers.ts.md#interface-GATE_KINDS) | constant | ×1 | ×1 | `merge_batch`: one run for several merges of the queue, recorded for the merge that ran it. | `src/frontend/lib/factory-answers/answers.ts:600` |
| [`GateKind`](factory-answers/answers.ts.md#interface-GateKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:601` |
| [`GateTime`](factory-answers/answers.ts.md#interface-GateTime) | type | ×1 | ×1 | Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those… | `src/frontend/lib/factory-answers/answers.ts:624` |
| [`GraphNode`](factory-answers/answers.ts.md#interface-GraphNode) | type | ×1 | ×1 | `state`: a wave's stage, a task's state, an agent's status; null for a brainstorm record. `cost` (dollars, unrounded)… | `src/frontend/lib/factory-answers/answers.ts:378` |
| [`GraphNodeKind`](factory-answers/answers.ts.md#interface-GraphNodeKind) | type | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:358` |
| [`GraphSpan`](factory-answers/answers.ts.md#interface-GraphSpan) | type | ×1 | ×2 | ISO times; `end` null while it runs or does not rest, never earlier than `start`. | `src/frontend/lib/factory-answers/answers.ts:363` |
| [`GraphStatus`](factory-answers/answers.ts.md#interface-GraphStatus) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:359` |
| [`GraphTokens`](factory-answers/answers.ts.md#interface-GraphTokens) | type | ×1 | ×2 | `input` the uncached input: the four never overlap. | `src/frontend/lib/factory-answers/answers.ts:361` |
| [`InsightFinding`](factory-answers/answers.ts.md#interface-InsightFinding) | type | ×1 | ×2 | One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline;… | `src/frontend/lib/factory-answers/answers.ts:826` |
| [`InsightLane`](factory-answers/answers.ts.md#interface-InsightLane) | type | ×1 | ×6 | One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown. | `src/frontend/lib/factory-answers/answers.ts:683` |
| [`InsightOutlier`](factory-answers/answers.ts.md#interface-InsightOutlier) | type | ×1 | ×4 | An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `&lt;type>:&lt;id>`… | `src/frontend/lib/factory-answers/answers.ts:580` |
| [`MODEL_ROLES`](factory-answers/answers.ts.md#interface-MODEL_ROLES) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:98` |
| [`MachineInsight`](factory-answers/answers.ts.md#interface-MachineInsight) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:770-786` |
| [`MachineUsage`](factory-answers/answers.ts.md#interface-MachineUsage) | type | ×1 | ×1 | Every figure is null when it could not be measured. | `src/frontend/lib/factory-answers/answers.ts:689-696` |
| [`OrchestrationOverhead`](factory-answers/answers.ts.md#interface-OrchestrationOverhead) | type | ×1 | ×2 | Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to… | `src/frontend/lib/factory-answers/answers.ts:642-645` |
| [`PROVIDER_EVENT_KINDS`](factory-answers/answers.ts.md#interface-PROVIDER_EVENT_KINDS) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:602` |
| [`ParallelismInsight`](factory-answers/answers.ts.md#interface-ParallelismInsight) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:649` |
| [`PlanAnswer`](factory-answers/answers.ts.md#interface-PlanAnswer) | type | ×1 | ×2 | The answer of `plans.get`. `standing`: where the whole plan stands over all its repositories, as its node in… | `src/frontend/lib/factory-answers/answers.ts:350` |
| [`PlanView`](factory-answers/answers.ts.md#interface-PlanView) | interface | ×1 | ×1 | A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.… | `src/frontend/lib/factory-answers/answers.ts:305-312` |
| [`ProviderEventKind`](factory-answers/answers.ts.md#interface-ProviderEventKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:603` |
| [`RoleWaiting`](factory-answers/answers.ts.md#interface-RoleWaiting) | type | ×1 | ×3 | waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first. | `src/frontend/lib/factory-answers/answers.ts:657` |
| [`Roles`](factory-answers/answers.ts.md#interface-Roles) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:101` |
| [`SessionFigures`](factory-answers/answers.ts.md#interface-SessionFigures) | interface | ×1 | ×1 | What an agent's session files give, summed over its sessions. | `src/frontend/lib/factory-answers/answers.ts:429-450` |
| [`SettingsSource`](factory-answers/answers.ts.md#interface-SettingsSource) | type | ×1 | ×1 | Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch. | `src/frontend/lib/factory-answers/answers.ts:105` |
| [`Spread`](factory-answers/answers.ts.md#interface-Spread) | type | ×1 | ×1 | Median and 95th percentile of the known values (linear interpolation, as `FiveNumbers`); null without one. | `src/frontend/lib/factory-answers/answers.ts:732` |
| [`State`](factory-answers/answers.ts.md#interface-State) | type | ×1 | ×1 | `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a task… | `src/frontend/lib/factory-answers/answers.ts:23` |
| [`SummaryWave`](factory-answers/answers.ts.md#interface-SummaryWave) | type | ×1 | ×1 | A wave a finding or the costliest list names; `figure`: its own figure in words. | `src/frontend/lib/factory-answers/answers.ts:824` |
| [`TASK_ROLES`](factory-answers/answers.ts.md#interface-TASK_ROLES) | constant | ×1 | ×1 | Which system prompt a task's agent starts with; absent: coder. | `src/frontend/lib/factory-answers/answers.ts:93` |
| [`TaskRole`](factory-answers/answers.ts.md#interface-TaskRole) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:94` |
| [`TaskTime`](factory-answers/answers.ts.md#interface-TaskTime) | type | ×1 | ×1 | Where a task's time went, ms, each null when its source recorded nothing; the parts need not sum to its duration. | `src/frontend/lib/factory-answers/answers.ts:805-822` |
| [`ToolFailures`](factory-answers/answers.ts.md#interface-ToolFailures) | type | ×1 | ×2 | Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures. | `src/frontend/lib/factory-answers/answers.ts:652` |
| [`ToolInputShare`](factory-answers/answers.ts.md#interface-ToolInputShare) | type | ×1 | ×2 | Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first. | `src/frontend/lib/factory-answers/answers.ts:639` |
| [`TreeRow`](factory-answers/answers.ts.md#interface-TreeRow) | interface | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:964-997` |
| [`TypeTotal`](factory-answers/answers.ts.md#interface-TypeTotal) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:1023` |
| [`Unknown`](factory-answers/answers.ts.md#interface-Unknown) | interface | ×1 | ×1 | Data a derivation could not know; `why`: one line. | `src/frontend/lib/factory-answers/answers.ts:887-891` |
| [`UsageSum`](factory-answers/answers.ts.md#interface-UsageSum) | type | ×1 | ×1 | `MachineUsage` of several launches or commands: CPU fields summed over the known, peaks the highest known, each null… | `src/frontend/lib/factory-answers/answers.ts:753` |
| [`WAVES_LIST_FULL_PARTS`](factory-answers/answers.ts.md#interface-WAVES_LIST_FULL_PARTS) | constant | ×1 | ×1 | The parts of the full answer, which a call without `parts` gets. | `src/frontend/lib/factory-answers/answers.ts:950` |
| [`WaveReview`](factory-answers/answers.ts.md#interface-WaveReview) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:180-194` |
| [`WaveStage`](factory-answers/answers.ts.md#interface-WaveStage) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:133` |
| [`WaveState`](factory-answers/answers.ts.md#interface-WaveState) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:348` |
| [`WaveTable`](factory-answers/answers.ts.md#interface-WaveTable) | interface | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:537-549` |
| [`WaveTableRow`](factory-answers/answers.ts.md#interface-WaveTableRow) | interface | ×1 | ×5 | One agent of a wave. | `src/frontend/lib/factory-answers/answers.ts:500-520` |
| [`WavesListAnswer`](factory-answers/answers.ts.md#interface-WavesListAnswer) | type | ×1 | ×1 | The answer of `waves.list`. | `src/frontend/lib/factory-answers/answers.ts:940` |
| [`WavesListParts`](factory-answers/answers.ts.md#interface-WavesListParts) | type | ×1 | ×1 | Every part a `waves.list` call can name in `parts`: those of the full answer and three short ones. | `src/frontend/lib/factory-answers/answers.ts:947` |
| [`WorkAction`](factory-answers/answers.ts.md#interface-WorkAction) | type | ×1 | ×2 | What the owner may do to the node now through `brainstorm.call` (contract plan-links). | `src/frontend/lib/factory-answers/answers.ts:393` |
| [`WorkState`](factory-answers/answers.ts.md#interface-WorkState) | type | ×1 | ×6 | draft: a plan the owner has not approved. parked: such a plan set aside by the owner. waiting: starts by itself once… | `src/frontend/lib/factory-answers/answers.ts:389` |

**`AgentType`** · `src/frontend/lib/factory-answers/answers.ts:416` · type · ×10 files · ×24 uses

```ts
export type AgentType
```

**`WorkGraph`** · `src/frontend/lib/factory-answers/answers.ts:412` · type · ×10 files · ×16 uses

```ts
export type WorkGraph
```

**`WorkNode`** · `src/frontend/lib/factory-answers/answers.ts:394-411` · type · ×5 files · ×56 uses

```ts
export type WorkNode
```

**`Tier`** · `src/frontend/lib/factory-answers/answers.ts:97` · type · ×4 files · ×5 uses

```ts
export type Tier
```

**`AgentRow`** · `src/frontend/lib/factory-answers/answers.ts:893-909` · interface · ×3 files · ×6 uses

```ts
export interface AgentRow extends AgentRun
```

One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it.

**`BrainstormRecordName`** · `src/frontend/lib/factory-answers/answers.ts:355` · type · ×3 files · ×15 uses

```ts
export type BrainstormRecordName
```

**`MapAgentView`** · `src/frontend/lib/factory-answers/answers.ts:1119-1127` · interface · ×3 files · ×6 uses

```ts
export interface MapAgentView
```

`note` only when the map cannot be read: then `parts` is empty.

**`WavesListPart`** · `src/frontend/lib/factory-answers/answers.ts:948` · type · ×3 files · ×5 uses

```ts
export type WavesListPart
```

**`AgentLaunch`** · `src/frontend/lib/factory-answers/answers.ts:37-43` · interface · ×2 files · ×2 uses

```ts
export interface AgentLaunch
```

One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed.

**`BrainstormAnswer`** · `src/frontend/lib/factory-answers/answers.ts:933` · type · ×2 files · ×4 uses

```ts
export type BrainstormAnswer
```

The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs, its relation graph and the work of its plans.

**`BrainstormItem`** · `src/frontend/lib/factory-answers/answers.ts:14` · type · ×2 files · ×2 uses

```ts
export type BrainstormItem
```

A brainstorm record's item as memory-store stores it: its record's fields beside these.

**`COMMIT_TITLE_RE`** · `src/frontend/lib/factory-answers/answers.ts:91` · constant · ×2 files · ×2 uses

```ts
export const COMMIT_TITLE_RE
```

A conventional commit subject: the form the title of a task or wave must have.

**`CONTEXT_PART_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:597` · constant · ×2 files · ×3 uses

```ts
export const CONTEXT_PART_KINDS
```

Every kind of part in an agent's first context.

**`FiveNumbers`** · `src/frontend/lib/factory-answers/answers.ts:576` · type · ×2 files · ×2 uses

```ts
export type FiveNumbers
```

Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default).

**`GraphCommit`** · `src/frontend/lib/factory-answers/answers.ts:365` · type · ×2 files · ×3 uses

```ts
export type GraphCommit
```

A merged task's commit: git's short hash and its subject line.

**`InsightSummary`** · `src/frontend/lib/factory-answers/answers.ts:830-845` · type · ×2 files · ×4 uses

```ts
export type InsightSummary
```

What stands out in the waves begun from `from` to the answer's `at`, against those from `baselineFrom` to `from`.

**`Insights`** · `src/frontend/lib/factory-answers/answers.ts:847-885` · interface · ×2 files · ×7 uses

```ts
export interface Insights
```

The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave, `trend` only for all.

**`MapViewPart`** · `src/frontend/lib/factory-answers/answers.ts:1117` · type · ×2 files · ×5 uses

```ts
export type MapViewPart
```

One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always part.

**`MapViewRole`** · `src/frontend/lib/factory-answers/answers.ts:1113` · type · ×2 files · ×4 uses

```ts
export type MapViewRole
```

**`OrchestratorView`** · `src/frontend/lib/factory-answers/answers.ts:914-931` · interface · ×2 files · ×2 uses

```ts
export interface OrchestratorView
```

A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of
writing. `context`: the tokens its session holds now.

**`RUNTIME_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:621` · constant · ×2 files · ×2 uses

```ts
export const RUNTIME_PARTS
```

A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`.

**`RoleContext`** · `src/frontend/lib/factory-answers/answers.ts:613-618` · type · ×2 files · ×4 uses

```ts
export type RoleContext
```

Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no launch recorded in scope.

**`RoleInsight`** · `src/frontend/lib/factory-answers/answers.ts:582-595` · interface · ×2 files · ×3 uses

```ts
export interface RoleInsight
```

One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a separate total.

**`RoleSum`** · `src/frontend/lib/factory-answers/answers.ts:522-527` · interface · ×2 files · ×3 uses

```ts
export interface RoleSum
```

Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and `cost` as `sumKnown`.

**`RuntimeBreakdown`** · `src/frontend/lib/factory-answers/answers.ts:625-631` · type · ×2 files · ×4 uses

```ts
export type RuntimeBreakdown
```

**`SpecificationOutcome`** · `src/frontend/lib/factory-answers/answers.ts:675-681` · type · ×2 files · ×8 uses

```ts
export type SpecificationOutcome
```

A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null while a wave runs.

**`TIERS`** · `src/frontend/lib/factory-answers/answers.ts:96` · constant · ×2 files · ×2 uses

```ts
export const TIERS
```

The model tiers a project names; `roles` say which role runs on which.

**`Usage`** · `src/frontend/lib/factory-answers/answers.ts:107` · type · ×2 files · ×2 uses

```ts
export type Usage
```

Tokens and cost (dollars) of model calls; `input` is uncached input tokens.

**`WaveListRow`** · `src/frontend/lib/factory-answers/answers.ts:942` · type · ×2 files · ×2 uses

```ts
export type WaveListRow
```

A wave as one line of a listing: the fields of its `WaveView` that need no text of its work.

**`WaveView`** · `src/frontend/lib/factory-answers/answers.ts:209-262` · interface · ×2 files · ×3 uses

```ts
export interface WaveView extends Omit<WaveDeclaration, "overrides" | "after" | "base" | "contracts">
```

A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks.

**`WorkKind`** · `src/frontend/lib/factory-answers/answers.ts:380` · type · ×2 files · ×3 uses

```ts
export type WorkKind
```

**`WorkLink`** · `src/frontend/lib/factory-answers/answers.ts:391` · type · ×2 files · ×3 uses

```ts
export type WorkLink
```

`fulfilled`: the dependency no longer holds the node back. `reason`: the text stored with a plan's link; null without one and for waves and tasks.

**`ArchitectView`** · `src/frontend/lib/factory-answers/answers.ts:317-327` · interface · ×1 files · ×1 uses

```ts
export interface ArchitectView
```

The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file;
`time` (ms) null: an interrupted turn has none to end at.

**`BrainstormGraph`** · `src/frontend/lib/factory-answers/answers.ts:379` · type · ×1 files · ×1 uses

```ts
export type BrainstormGraph
```

**`BrainstormLog`** · `src/frontend/lib/factory-answers/answers.ts:356` · type · ×1 files · ×1 uses

```ts
export type BrainstormLog
```

**`ContextPartKind`** · `src/frontend/lib/factory-answers/answers.ts:598` · type · ×1 files · ×1 uses

```ts
export type ContextPartKind
```

**`ErrorLog`** · `src/frontend/lib/factory-answers/answers.ts:667-672` · type · ×1 files · ×3 uses

```ts
export type ErrorLog
```

Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider` them per provider ("unknown" for null).

**`FactoryTree`** · `src/frontend/lib/factory-answers/answers.ts:1006-1013` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTree
```

**`GATE_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:600` · constant · ×1 files · ×1 uses

```ts
export const GATE_KINDS
```

`merge_batch`: one run for several merges of the queue, recorded for the merge that ran it.

**`GateKind`** · `src/frontend/lib/factory-answers/answers.ts:601` · type · ×1 files · ×1 uses

```ts
export type GateKind
```

**`GateTime`** · `src/frontend/lib/factory-answers/answers.ts:624` · type · ×1 files · ×1 uses

```ts
export type GateTime
```

Summed over gate facts; parallel gates overlap, so not part of the partition. `failed`: runs a check failed, not those killed or on a broken environment.

**`GraphNode`** · `src/frontend/lib/factory-answers/answers.ts:378` · type · ×1 files · ×1 uses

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

**`GraphNodeKind`** · `src/frontend/lib/factory-answers/answers.ts:358` · type · ×1 files · ×3 uses

```ts
export type GraphNodeKind
```

**`GraphSpan`** · `src/frontend/lib/factory-answers/answers.ts:363` · type · ×1 files · ×2 uses

```ts
export type GraphSpan
```

ISO times; `end` null while it runs or does not rest, never earlier than `start`.

**`GraphStatus`** · `src/frontend/lib/factory-answers/answers.ts:359` · type · ×1 files · ×1 uses

```ts
export type GraphStatus
```

**`GraphTokens`** · `src/frontend/lib/factory-answers/answers.ts:361` · type · ×1 files · ×2 uses

```ts
export type GraphTokens
```

`input` the uncached input: the four never overlap.

**`InsightFinding`** · `src/frontend/lib/factory-answers/answers.ts:826` · type · ×1 files · ×2 uses

```ts
export type InsightFinding
```

One notable fact of the recent waves in words, with the comparison behind it. `worse`/`better`: against the baseline; `note`: within the recent waves.

**`InsightLane`** · `src/frontend/lib/factory-answers/answers.ts:683` · type · ×1 files · ×6 uses

```ts
export type InsightLane
```

One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown.

**`InsightOutlier`** · `src/frontend/lib/factory-answers/answers.ts:580` · type · ×1 files · ×4 uses

```ts
export type InsightOutlier
```

An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `<type>:<id>` handle. Never on cost.

**`MODEL_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:98` · constant · ×1 files · ×1 uses

```ts
export const MODEL_ROLES
```

**`MachineInsight`** · `src/frontend/lib/factory-answers/answers.ts:770-786` · type · ×1 files · ×1 uses

```ts
export type MachineInsight
```

**`MachineUsage`** · `src/frontend/lib/factory-answers/answers.ts:689-696` · type · ×1 files · ×1 uses

```ts
export type MachineUsage
```

Every figure is null when it could not be measured.

**`OrchestrationOverhead`** · `src/frontend/lib/factory-answers/answers.ts:642-645` · type · ×1 files · ×2 uses

```ts
export type OrchestrationOverhead
```

Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to its first task's start.

**`PROVIDER_EVENT_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:602` · constant · ×1 files · ×1 uses

```ts
export const PROVIDER_EVENT_KINDS
```

**`ParallelismInsight`** · `src/frontend/lib/factory-answers/answers.ts:649` · type · ×1 files · ×2 uses

```ts
export type ParallelismInsight
```

**`PlanAnswer`** · `src/frontend/lib/factory-answers/answers.ts:350` · type · ×1 files · ×2 uses

```ts
export type PlanAnswer
```

The answer of `plans.get`. `standing`: where the whole plan stands over all its repositories, as its node in `BrainstormAnswer.work` says; `stage` is this store's alone.

**`PlanView`** · `src/frontend/lib/factory-answers/answers.ts:305-312` · interface · ×1 files · ×1 uses

```ts
export interface PlanView
```

A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.
`usage`: `runsUsage` of its agents, cost in dollars; null: none known.

**`ProviderEventKind`** · `src/frontend/lib/factory-answers/answers.ts:603` · type · ×1 files · ×1 uses

```ts
export type ProviderEventKind
```

**`RoleWaiting`** · `src/frontend/lib/factory-answers/answers.ts:657` · type · ×1 files · ×3 uses

```ts
export type RoleWaiting
```

waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first.

**`Roles`** · `src/frontend/lib/factory-answers/answers.ts:101` · type · ×1 files · ×1 uses

```ts
export type Roles
```

**`SessionFigures`** · `src/frontend/lib/factory-answers/answers.ts:429-450` · interface · ×1 files · ×1 uses

```ts
export interface SessionFigures
```

What an agent's session files give, summed over its sessions.

**`SettingsSource`** · `src/frontend/lib/factory-answers/answers.ts:105` · type · ×1 files · ×1 uses

```ts
export type SettingsSource
```

Where a repository's stored settings come from: its `factory.yaml` as committed at the tip of its default branch.

**`Spread`** · `src/frontend/lib/factory-answers/answers.ts:732` · type · ×1 files · ×1 uses

```ts
export type Spread
```

Median and 95th percentile of the known values (linear interpolation, as `FiveNumbers`); null without one.

**`State`** · `src/frontend/lib/factory-answers/answers.ts:23` · type · ×1 files · ×1 uses

```ts
export type State
```

`waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
verdict comes as `/factory reviewed`.

**`SummaryWave`** · `src/frontend/lib/factory-answers/answers.ts:824` · type · ×1 files · ×1 uses

```ts
export type SummaryWave
```

A wave a finding or the costliest list names; `figure`: its own figure in words.

**`TASK_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:93` · constant · ×1 files · ×1 uses

```ts
export const TASK_ROLES
```

Which system prompt a task's agent starts with; absent: coder.

**`TaskRole`** · `src/frontend/lib/factory-answers/answers.ts:94` · type · ×1 files · ×1 uses

```ts
export type TaskRole
```

**`TaskTime`** · `src/frontend/lib/factory-answers/answers.ts:805-822` · type · ×1 files · ×1 uses

```ts
export type TaskTime
```

Where a task's time went, ms, each null when its source recorded nothing; the parts need not sum to its duration.

**`ToolFailures`** · `src/frontend/lib/factory-answers/answers.ts:652` · type · ×1 files · ×2 uses

```ts
export type ToolFailures
```

Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures.

**`ToolInputShare`** · `src/frontend/lib/factory-answers/answers.ts:639` · type · ×1 files · ×2 uses

```ts
export type ToolInputShare
```

Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first.

**`TreeRow`** · `src/frontend/lib/factory-answers/answers.ts:964-997` · interface · ×1 files · ×1 uses

```ts
export interface TreeRow
```

**`TypeTotal`** · `src/frontend/lib/factory-answers/answers.ts:1023` · type · ×1 files · ×1 uses

```ts
export type TypeTotal
```

**`Unknown`** · `src/frontend/lib/factory-answers/answers.ts:887-891` · interface · ×1 files · ×1 uses

```ts
export interface Unknown
```

Data a derivation could not know; `why`: one line.

**`UsageSum`** · `src/frontend/lib/factory-answers/answers.ts:753` · type · ×1 files · ×1 uses

```ts
export type UsageSum
```

`MachineUsage` of several launches or commands: CPU fields summed over the known, peaks the highest known, each null when none is known.

**`WAVES_LIST_FULL_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:950` · constant · ×1 files · ×1 uses

```ts
export const WAVES_LIST_FULL_PARTS
```

The parts of the full answer, which a call without `parts` gets.

**`WaveReview`** · `src/frontend/lib/factory-answers/answers.ts:180-194` · type · ×1 files · ×1 uses

```ts
export type WaveReview
```

**`WaveStage`** · `src/frontend/lib/factory-answers/answers.ts:133` · type · ×1 files · ×1 uses

```ts
export type WaveStage
```

**`WaveState`** · `src/frontend/lib/factory-answers/answers.ts:348` · type · ×1 files · ×1 uses

```ts
export type WaveState
```

**`WaveTable`** · `src/frontend/lib/factory-answers/answers.ts:537-549` · interface · ×1 files · ×3 uses

```ts
export interface WaveTable
```

**`WaveTableRow`** · `src/frontend/lib/factory-answers/answers.ts:500-520` · interface · ×1 files · ×5 uses

```ts
export interface WaveTableRow
```

One agent of a wave.

**`WavesListAnswer`** · `src/frontend/lib/factory-answers/answers.ts:940` · type · ×1 files · ×1 uses

```ts
export type WavesListAnswer
```

The answer of `waves.list`.
- `brainstormRef`: the brainstorm of the session `origin`; null without a brainstorm session's `origin`
- `brainstorm`: what `brainstormRef` names, in full; null with it, and in a `brief` answer
- `workspaces`: the open workspaces of the listing's repository, every open one without a repository

**`WavesListParts`** · `src/frontend/lib/factory-answers/answers.ts:947` · type · ×1 files · ×1 uses

```ts
export type WavesListParts
```

Every part a `waves.list` call can name in `parts`: those of the full answer and three short ones.
- `waveRows`: `waves` as rows; `activeAgents`: the active ones of `agents.rows`; `cost`: `tree.header.cost`

**`WorkAction`** · `src/frontend/lib/factory-answers/answers.ts:393` · type · ×1 files · ×2 uses

```ts
export type WorkAction
```

What the owner may do to the node now through `brainstorm.call` (contract plan-links).

**`WorkState`** · `src/frontend/lib/factory-answers/answers.ts:389` · type · ×1 files · ×6 uses

```ts
export type WorkState
```

draft: a plan the owner has not approved. parked: such a plan set aside by the owner.
waiting: starts by itself once every `after` link is fulfilled, or once what `waitingFor` names is there.
ready: nothing left to wait for, not started yet (short-lived). running: started, not final.
done: a landed plan, a merged wave, a merged task. cancelled: final without result.
stuck: does not go on by itself (a failed landing, a refused start, a blocked wave, a blocked task, or waiting
behind a dependency that is cancelled or stuck).
