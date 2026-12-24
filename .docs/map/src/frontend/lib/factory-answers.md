# `src/frontend/lib/factory-answers`

The frontend's local copy of what the agent factory accepts and answers: its actions, answer types and sample data.

The agent factory runs coding agents in the background and lives in a package of its own. This copy lets the app's factory and agent views type and check the factory's data without depending on that package. A sync script copies the answer types and samples from the factory package at a named commit; the samples are typed against the types, so one that no longer fits fails the type check. Each versioned answer has its current version number here, for a client to compare with the version an answer carries.

## Boundaries

- The answer types and samples are never edited by hand: they change in packages/agent-factory and arrive through scripts/sync-factory-answers.sh, which overwrites them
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
| [`actions.json`](factory-answers/actions.json.md)           | Catalogue of every action the agent factory accepts: what it does, its parameters and whether it changes state |
| [`answer-samples.ts`](factory-answers/answer-samples.ts.md) | Generated example of each versioned agent-factory answer, type-checked against the copied answer types. |
| [`answers.ts`](factory-answers/answers.ts.md)               | Generated copy of the agent factory's answer types: the shape of all factory data the frontend reads. |

## Imported by

- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/lib/domain/`](domain.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentType`](factory-answers/answers.ts.md#interface-AgentType) | type | ×9 | ×19 |  | `src/frontend/lib/factory-answers/answers.ts:377` |
| [`Tier`](factory-answers/answers.ts.md#interface-Tier) | type | ×4 | ×5 |  | `src/frontend/lib/factory-answers/answers.ts:95` |
| [`AgentRow`](factory-answers/answers.ts.md#interface-AgentRow) | interface | ×3 | ×6 | One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it. | `src/frontend/lib/factory-answers/answers.ts:665-681` |
| [`BrainstormRecordName`](factory-answers/answers.ts.md#interface-BrainstormRecordName) | type | ×3 | ×15 |  | `src/frontend/lib/factory-answers/answers.ts:349` |
| [`MapAgentView`](factory-answers/answers.ts.md#interface-MapAgentView) | interface | ×3 | ×6 | `note` only when the map cannot be read: then `parts` is empty. | `src/frontend/lib/factory-answers/answers.ts:848-856` |
| [`AgentLaunch`](factory-answers/answers.ts.md#interface-AgentLaunch) | interface | ×2 | ×2 | One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed. | `src/frontend/lib/factory-answers/answers.ts:37-43` |
| [`BrainstormAnswer`](factory-answers/answers.ts.md#interface-BrainstormAnswer) | type | ×2 | ×4 | The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs and its relation graph. | `src/frontend/lib/factory-answers/answers.ts:705` |
| [`BrainstormItem`](factory-answers/answers.ts.md#interface-BrainstormItem) | type | ×2 | ×2 | A brainstorm record's item as memory-store stores it: its record's fields beside these. | `src/frontend/lib/factory-answers/answers.ts:14` |
| [`CONTEXT_PART_KINDS`](factory-answers/answers.ts.md#interface-CONTEXT_PART_KINDS) | constant | ×2 | ×3 | Every kind of part in an agent's first context. | `src/frontend/lib/factory-answers/answers.ts:543` |
| [`FiveNumbers`](factory-answers/answers.ts.md#interface-FiveNumbers) | type | ×2 | ×2 | Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default). | `src/frontend/lib/factory-answers/answers.ts:522` |
| [`GraphCommit`](factory-answers/answers.ts.md#interface-GraphCommit) | type | ×2 | ×3 | A merged task's commit: git's short hash and its subject line. | `src/frontend/lib/factory-answers/answers.ts:359` |
| [`Insights`](factory-answers/answers.ts.md#interface-Insights) | interface | ×2 | ×6 | The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave,… | `src/frontend/lib/factory-answers/answers.ts:626-657` |
| [`MapViewPart`](factory-answers/answers.ts.md#interface-MapViewPart) | type | ×2 | ×5 | One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always… | `src/frontend/lib/factory-answers/answers.ts:846` |
| [`MapViewRole`](factory-answers/answers.ts.md#interface-MapViewRole) | type | ×2 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:842` |
| [`OrchestratorView`](factory-answers/answers.ts.md#interface-OrchestratorView) | interface | ×2 | ×2 | A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of… | `src/frontend/lib/factory-answers/answers.ts:686-703` |
| [`RUNTIME_PARTS`](factory-answers/answers.ts.md#interface-RUNTIME_PARTS) | constant | ×2 | ×2 | A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`. | `src/frontend/lib/factory-answers/answers.ts:566` |
| [`RoleContext`](factory-answers/answers.ts.md#interface-RoleContext) | type | ×2 | ×4 | Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no… | `src/frontend/lib/factory-answers/answers.ts:558-563` |
| [`RoleInsight`](factory-answers/answers.ts.md#interface-RoleInsight) | interface | ×2 | ×3 | One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a… | `src/frontend/lib/factory-answers/answers.ts:528-541` |
| [`RoleSum`](factory-answers/answers.ts.md#interface-RoleSum) | interface | ×2 | ×3 | Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and… | `src/frontend/lib/factory-answers/answers.ts:468-473` |
| [`RuntimeBreakdown`](factory-answers/answers.ts.md#interface-RuntimeBreakdown) | type | ×2 | ×4 |  | `src/frontend/lib/factory-answers/answers.ts:570-576` |
| [`SpecificationOutcome`](factory-answers/answers.ts.md#interface-SpecificationOutcome) | type | ×2 | ×8 | A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null… | `src/frontend/lib/factory-answers/answers.ts:614-620` |
| [`TIERS`](factory-answers/answers.ts.md#interface-TIERS) | constant | ×2 | ×2 | The model tiers a project names; `roles` say which role runs on which. | `src/frontend/lib/factory-answers/answers.ts:94` |
| [`Usage`](factory-answers/answers.ts.md#interface-Usage) | type | ×2 | ×2 | Tokens and cost (dollars) of model calls; `input` is uncached input tokens. | `src/frontend/lib/factory-answers/answers.ts:105` |
| [`WaveView`](factory-answers/answers.ts.md#interface-WaveView) | interface | ×2 | ×3 | A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks. | `src/frontend/lib/factory-answers/answers.ts:207-260` |
| [`ArchitectView`](factory-answers/answers.ts.md#interface-ArchitectView) | interface | ×1 | ×1 | The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file; `time`… | `src/frontend/lib/factory-answers/answers.ts:311-321` |
| [`BrainstormGraph`](factory-answers/answers.ts.md#interface-BrainstormGraph) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:373` |
| [`BrainstormLog`](factory-answers/answers.ts.md#interface-BrainstormLog) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:350` |
| [`ContextPartKind`](factory-answers/answers.ts.md#interface-ContextPartKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:544` |
| [`ErrorLog`](factory-answers/answers.ts.md#interface-ErrorLog) | type | ×1 | ×3 | Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider`… | `src/frontend/lib/factory-answers/answers.ts:606-611` |
| [`FactoryTree`](factory-answers/answers.ts.md#interface-FactoryTree) | interface | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:764-771` |
| [`GATE_KINDS`](factory-answers/answers.ts.md#interface-GATE_KINDS) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:545` |
| [`GateKind`](factory-answers/answers.ts.md#interface-GateKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:546` |
| [`GateTime`](factory-answers/answers.ts.md#interface-GateTime) | type | ×1 | ×1 | Summed over gate facts; parallel gates overlap, so not part of the partition. | `src/frontend/lib/factory-answers/answers.ts:569` |
| [`GraphNode`](factory-answers/answers.ts.md#interface-GraphNode) | type | ×1 | ×1 | `state`: a wave's stage, a task's state, an agent's status; null for a brainstorm record. `cost` (dollars, unrounded)… | `src/frontend/lib/factory-answers/answers.ts:372` |
| [`GraphNodeKind`](factory-answers/answers.ts.md#interface-GraphNodeKind) | type | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:352` |
| [`GraphSpan`](factory-answers/answers.ts.md#interface-GraphSpan) | type | ×1 | ×2 | ISO times; `end` null while it runs or does not rest, never earlier than `start`. | `src/frontend/lib/factory-answers/answers.ts:357` |
| [`GraphStatus`](factory-answers/answers.ts.md#interface-GraphStatus) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:353` |
| [`GraphTokens`](factory-answers/answers.ts.md#interface-GraphTokens) | type | ×1 | ×2 | `input` the uncached input: the four never overlap. | `src/frontend/lib/factory-answers/answers.ts:355` |
| [`InsightLane`](factory-answers/answers.ts.md#interface-InsightLane) | type | ×1 | ×6 | One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown. | `src/frontend/lib/factory-answers/answers.ts:622` |
| [`InsightOutlier`](factory-answers/answers.ts.md#interface-InsightOutlier) | type | ×1 | ×4 | An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `&lt;type>:&lt;id>`… | `src/frontend/lib/factory-answers/answers.ts:526` |
| [`MODEL_ROLES`](factory-answers/answers.ts.md#interface-MODEL_ROLES) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:96` |
| [`OrchestrationOverhead`](factory-answers/answers.ts.md#interface-OrchestrationOverhead) | type | ×1 | ×2 | Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to… | `src/frontend/lib/factory-answers/answers.ts:587-590` |
| [`PROVIDER_EVENT_KINDS`](factory-answers/answers.ts.md#interface-PROVIDER_EVENT_KINDS) | constant | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:547` |
| [`ParallelismInsight`](factory-answers/answers.ts.md#interface-ParallelismInsight) | type | ×1 | ×2 |  | `src/frontend/lib/factory-answers/answers.ts:594` |
| [`PlanAnswer`](factory-answers/answers.ts.md#interface-PlanAnswer) | type | ×1 | ×2 | The answer of `plans.get`. | `src/frontend/lib/factory-answers/answers.ts:344` |
| [`PlanView`](factory-answers/answers.ts.md#interface-PlanView) | interface | ×1 | ×1 | A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.… | `src/frontend/lib/factory-answers/answers.ts:299-306` |
| [`ProviderEventKind`](factory-answers/answers.ts.md#interface-ProviderEventKind) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:548` |
| [`RoleWaiting`](factory-answers/answers.ts.md#interface-RoleWaiting) | type | ×1 | ×3 | waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first. | `src/frontend/lib/factory-answers/answers.ts:602` |
| [`Roles`](factory-answers/answers.ts.md#interface-Roles) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:99` |
| [`SessionFigures`](factory-answers/answers.ts.md#interface-SessionFigures) | interface | ×1 | ×1 | What an agent's session files give, summed over its sessions. | `src/frontend/lib/factory-answers/answers.ts:390-411` |
| [`State`](factory-answers/answers.ts.md#interface-State) | type | ×1 | ×1 | `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a task… | `src/frontend/lib/factory-answers/answers.ts:23` |
| [`TASK_ROLES`](factory-answers/answers.ts.md#interface-TASK_ROLES) | constant | ×1 | ×1 | Which system prompt a task's agent starts with; absent: coder. | `src/frontend/lib/factory-answers/answers.ts:91` |
| [`TaskRole`](factory-answers/answers.ts.md#interface-TaskRole) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:92` |
| [`ToolFailures`](factory-answers/answers.ts.md#interface-ToolFailures) | type | ×1 | ×2 | Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures. | `src/frontend/lib/factory-answers/answers.ts:597` |
| [`ToolInputShare`](factory-answers/answers.ts.md#interface-ToolInputShare) | type | ×1 | ×2 | Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first. | `src/frontend/lib/factory-answers/answers.ts:584` |
| [`TreeRow`](factory-answers/answers.ts.md#interface-TreeRow) | interface | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:722-755` |
| [`TrendPoint`](factory-answers/answers.ts.md#interface-TrendPoint) | type | ×1 | ×2 | One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks. | `src/frontend/lib/factory-answers/answers.ts:624` |
| [`TypeTotal`](factory-answers/answers.ts.md#interface-TypeTotal) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:781` |
| [`Unknown`](factory-answers/answers.ts.md#interface-Unknown) | interface | ×1 | ×1 | Data a derivation could not know; `why`: one line. | `src/frontend/lib/factory-answers/answers.ts:659-663` |
| [`WaveReview`](factory-answers/answers.ts.md#interface-WaveReview) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:180-192` |
| [`WaveStage`](factory-answers/answers.ts.md#interface-WaveStage) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:133` |
| [`WaveState`](factory-answers/answers.ts.md#interface-WaveState) | type | ×1 | ×1 |  | `src/frontend/lib/factory-answers/answers.ts:342` |
| [`WaveTable`](factory-answers/answers.ts.md#interface-WaveTable) | interface | ×1 | ×3 |  | `src/frontend/lib/factory-answers/answers.ts:483-495` |
| [`WaveTableRow`](factory-answers/answers.ts.md#interface-WaveTableRow) | interface | ×1 | ×5 | One agent of a wave. | `src/frontend/lib/factory-answers/answers.ts:446-466` |
| [`WavesListAnswer`](factory-answers/answers.ts.md#interface-WavesListAnswer) | type | ×1 | ×1 | The answer of `waves.list`. | `src/frontend/lib/factory-answers/answers.ts:712` |

**`AgentType`** · `src/frontend/lib/factory-answers/answers.ts:377` · type · ×9 files · ×19 uses

```ts
export type AgentType
```

**`Tier`** · `src/frontend/lib/factory-answers/answers.ts:95` · type · ×4 files · ×5 uses

```ts
export type Tier
```

**`AgentRow`** · `src/frontend/lib/factory-answers/answers.ts:665-681` · interface · ×3 files · ×6 uses

```ts
export interface AgentRow extends AgentRun
```

One agent of a wave or a plan as one row (contract views-data/agent-row): its run and what the views show of it.

**`BrainstormRecordName`** · `src/frontend/lib/factory-answers/answers.ts:349` · type · ×3 files · ×15 uses

```ts
export type BrainstormRecordName
```

**`MapAgentView`** · `src/frontend/lib/factory-answers/answers.ts:848-856` · interface · ×3 files · ×6 uses

```ts
export interface MapAgentView
```

`note` only when the map cannot be read: then `parts` is empty.

**`AgentLaunch`** · `src/frontend/lib/factory-answers/answers.ts:37-43` · interface · ×2 files · ×2 uses

```ts
export interface AgentLaunch
```

One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed.

**`BrainstormAnswer`** · `src/frontend/lib/factory-answers/answers.ts:705` · type · ×2 files · ×4 uses

```ts
export type BrainstormAnswer
```

The answer of `brainstorm.get` and the `brainstorm` of `waves.list`: the brainstorm's logs and its relation graph.

**`BrainstormItem`** · `src/frontend/lib/factory-answers/answers.ts:14` · type · ×2 files · ×2 uses

```ts
export type BrainstormItem
```

A brainstorm record's item as memory-store stores it: its record's fields beside these.

**`CONTEXT_PART_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:543` · constant · ×2 files · ×3 uses

```ts
export const CONTEXT_PART_KINDS
```

Every kind of part in an agent's first context.

**`FiveNumbers`** · `src/frontend/lib/factory-answers/answers.ts:522` · type · ×2 files · ×2 uses

```ts
export type FiveNumbers
```

Five-number summary of `n` known values; quartiles interpolated linearly between closest ranks (numpy's default).

**`GraphCommit`** · `src/frontend/lib/factory-answers/answers.ts:359` · type · ×2 files · ×3 uses

```ts
export type GraphCommit
```

A merged task's commit: git's short hash and its subject line.

**`Insights`** · `src/frontend/lib/factory-answers/answers.ts:626-657` · interface · ×2 files · ×6 uses

```ts
export interface Insights
```

The `insights` answer: every final wave's kept figures (`all`), or one wave's (`wave`). `lanes` only for a wave, `trend` only for all.

**`MapViewPart`** · `src/frontend/lib/factory-answers/answers.ts:846` · type · ×2 files · ×5 uses

```ts
export type MapViewPart
```

One part as the launch context renders it; `path` the directory of an on-demand part, `""` the root and every always part.

**`MapViewRole`** · `src/frontend/lib/factory-answers/answers.ts:842` · type · ×2 files · ×4 uses

```ts
export type MapViewRole
```

**`OrchestratorView`** · `src/frontend/lib/factory-answers/answers.ts:686-703` · interface · ×2 files · ×2 uses

```ts
export interface OrchestratorView
```

A wave's orchestrator as clients see it: a row under its wave's row, and as its detail what it wrote, in order of
writing. `context`: the tokens its session holds now.

**`RUNTIME_PARTS`** · `src/frontend/lib/factory-answers/answers.ts:566` · constant · ×2 files · ×2 uses

```ts
export const RUNTIME_PARTS
```

A wave's wall time split so that every instant counts in exactly one part, in this precedence; parts sum to `wallMs`.

**`RoleContext`** · `src/frontend/lib/factory-answers/answers.ts:558-563` · type · ×2 files · ×4 uses

```ts
export type RoleContext
```

Context cost of a role: tokens from its table rows with figures, `launch` from its agents' launch facts; null: no launch recorded in scope.

**`RoleInsight`** · `src/frontend/lib/factory-answers/answers.ts:528-541` · interface · ×2 files · ×3 uses

```ts
export interface RoleInsight
```

One role's rows of the scope. `tokensByKind`: its rows' tokens by kind (`reasoning` is part of `output`); `cost` a separate total.

**`RoleSum`** · `src/frontend/lib/factory-answers/answers.ts:468-473` · interface · ×2 files · ×3 uses

```ts
export interface RoleSum
```

Rows of one role summed: `figures` summed (`peakContext` the largest), null when no row has figures; `wallMs` and `cost` as `sumKnown`.

**`RuntimeBreakdown`** · `src/frontend/lib/factory-answers/answers.ts:570-576` · type · ×2 files · ×4 uses

```ts
export type RuntimeBreakdown
```

**`SpecificationOutcome`** · `src/frontend/lib/factory-answers/answers.ts:614-620` · type · ×2 files · ×8 uses

```ts
export type SpecificationOutcome
```

A specification's inputs against its outcome; `inputs` null: its plan has no spec inputs recorded, `durationMs` null while a wave runs.

**`TIERS`** · `src/frontend/lib/factory-answers/answers.ts:94` · constant · ×2 files · ×2 uses

```ts
export const TIERS
```

The model tiers a project names; `roles` say which role runs on which.

**`Usage`** · `src/frontend/lib/factory-answers/answers.ts:105` · type · ×2 files · ×2 uses

```ts
export type Usage
```

Tokens and cost (dollars) of model calls; `input` is uncached input tokens.

**`WaveView`** · `src/frontend/lib/factory-answers/answers.ts:207-260` · interface · ×2 files · ×3 uses

```ts
export interface WaveView extends Omit<WaveDeclaration, "overrides" | "after" | "base" | "contracts">
```

A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks.

**`ArchitectView`** · `src/frontend/lib/factory-answers/answers.ts:311-321` · interface · ×1 files · ×1 uses

```ts
export interface ArchitectView
```

The plan's architect: its turns' sessions, cost in dollars. `usage` null: a turn that ran wrote no session file;
`time` (ms) null: an interrupted turn has none to end at.

**`BrainstormGraph`** · `src/frontend/lib/factory-answers/answers.ts:373` · type · ×1 files · ×1 uses

```ts
export type BrainstormGraph
```

**`BrainstormLog`** · `src/frontend/lib/factory-answers/answers.ts:350` · type · ×1 files · ×1 uses

```ts
export type BrainstormLog
```

**`ContextPartKind`** · `src/frontend/lib/factory-answers/answers.ts:544` · type · ×1 files · ×1 uses

```ts
export type ContextPartKind
```

**`ErrorLog`** · `src/frontend/lib/factory-answers/answers.ts:606-611` · type · ×1 files · ×3 uses

```ts
export type ErrorLog
```

Provider events in scope, oldest first; `incidents` count events of kind stop_reason or slow_response, `byProvider` them per provider ("unknown" for null).

**`FactoryTree`** · `src/frontend/lib/factory-answers/answers.ts:764-771` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTree
```

**`GATE_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:545` · constant · ×1 files · ×1 uses

```ts
export const GATE_KINDS
```

**`GateKind`** · `src/frontend/lib/factory-answers/answers.ts:546` · type · ×1 files · ×1 uses

```ts
export type GateKind
```

**`GateTime`** · `src/frontend/lib/factory-answers/answers.ts:569` · type · ×1 files · ×1 uses

```ts
export type GateTime
```

Summed over gate facts; parallel gates overlap, so not part of the partition.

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

**`GraphNodeKind`** · `src/frontend/lib/factory-answers/answers.ts:352` · type · ×1 files · ×3 uses

```ts
export type GraphNodeKind
```

**`GraphSpan`** · `src/frontend/lib/factory-answers/answers.ts:357` · type · ×1 files · ×2 uses

```ts
export type GraphSpan
```

ISO times; `end` null while it runs or does not rest, never earlier than `start`.

**`GraphStatus`** · `src/frontend/lib/factory-answers/answers.ts:353` · type · ×1 files · ×1 uses

```ts
export type GraphStatus
```

**`GraphTokens`** · `src/frontend/lib/factory-answers/answers.ts:355` · type · ×1 files · ×2 uses

```ts
export type GraphTokens
```

`input` the uncached input: the four never overlap.

**`InsightLane`** · `src/frontend/lib/factory-answers/answers.ts:622` · type · ×1 files · ×6 uses

```ts
export type InsightLane
```

One run of a wave on its timeline: ms since the wave began; `endMs` null when its time at work is unknown.

**`InsightOutlier`** · `src/frontend/lib/factory-answers/answers.ts:526` · type · ×1 files · ×4 uses

```ts
export type InsightOutlier
```

An agent row strictly above its role's `threshold` (Q3 + 1.5 × IQR within the scope); `agent`: its `<type>:<id>` handle. Never on cost.

**`MODEL_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:96` · constant · ×1 files · ×1 uses

```ts
export const MODEL_ROLES
```

**`OrchestrationOverhead`** · `src/frontend/lib/factory-answers/answers.ts:587-590` · type · ×1 files · ×2 uses

```ts
export type OrchestrationOverhead
```

Rows of roles orchestrator, architect and scout against all rows of the scope; `firstTask`: ms from a wave's start to its first task's start.

**`PROVIDER_EVENT_KINDS`** · `src/frontend/lib/factory-answers/answers.ts:547` · constant · ×1 files · ×1 uses

```ts
export const PROVIDER_EVENT_KINDS
```

**`ParallelismInsight`** · `src/frontend/lib/factory-answers/answers.ts:594` · type · ×1 files · ×2 uses

```ts
export type ParallelismInsight
```

**`PlanAnswer`** · `src/frontend/lib/factory-answers/answers.ts:344` · type · ×1 files · ×2 uses

```ts
export type PlanAnswer
```

The answer of `plans.get`.

**`PlanView`** · `src/frontend/lib/factory-answers/answers.ts:299-306` · interface · ×1 files · ×1 uses

```ts
export interface PlanView
```

A plan's own agents as clients see them: its architect and its scouts (caller kind `plan`), rows above the waves.
`usage`: `runsUsage` of its agents, cost in dollars; null: none known.

**`ProviderEventKind`** · `src/frontend/lib/factory-answers/answers.ts:548` · type · ×1 files · ×1 uses

```ts
export type ProviderEventKind
```

**`RoleWaiting`** · `src/frontend/lib/factory-answers/answers.ts:602` · type · ×1 files · ×3 uses

```ts
export type RoleWaiting
```

waitingMs over wallMs of a role's rows with both known; `top`: the 3 rows of highest share, highest first.

**`Roles`** · `src/frontend/lib/factory-answers/answers.ts:99` · type · ×1 files · ×1 uses

```ts
export type Roles
```

**`SessionFigures`** · `src/frontend/lib/factory-answers/answers.ts:390-411` · interface · ×1 files · ×1 uses

```ts
export interface SessionFigures
```

What an agent's session files give, summed over its sessions.

**`State`** · `src/frontend/lib/factory-answers/answers.ts:23` · type · ×1 files · ×1 uses

```ts
export type State
```

`waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
verdict comes as `/factory reviewed`.

**`TASK_ROLES`** · `src/frontend/lib/factory-answers/answers.ts:91` · constant · ×1 files · ×1 uses

```ts
export const TASK_ROLES
```

Which system prompt a task's agent starts with; absent: coder.

**`TaskRole`** · `src/frontend/lib/factory-answers/answers.ts:92` · type · ×1 files · ×1 uses

```ts
export type TaskRole
```

**`ToolFailures`** · `src/frontend/lib/factory-answers/answers.ts:597` · type · ×1 files · ×2 uses

```ts
export type ToolFailures
```

Failed calls of a tool, from the tool-failure logs; probes (`SessionFigures.probes`) are no failures.

**`ToolInputShare`** · `src/frontend/lib/factory-answers/answers.ts:584` · type · ×1 files · ×2 uses

```ts
export type ToolInputShare
```

Share of a role's summed tool input tokens (estimated: characters / CHARS_PER_TOKEN); most first.

**`TreeRow`** · `src/frontend/lib/factory-answers/answers.ts:722-755` · interface · ×1 files · ×1 uses

```ts
export interface TreeRow
```

**`TrendPoint`** · `src/frontend/lib/factory-answers/answers.ts:624` · type · ×1 files · ×2 uses

```ts
export type TrendPoint
```

One landed plan's waves in scope, per done task; every per-task figure is null at 0 done tasks.

**`TypeTotal`** · `src/frontend/lib/factory-answers/answers.ts:781` · type · ×1 files · ×1 uses

```ts
export type TypeTotal
```

**`Unknown`** · `src/frontend/lib/factory-answers/answers.ts:659-663` · interface · ×1 files · ×1 uses

```ts
export interface Unknown
```

Data a derivation could not know; `why`: one line.

**`WaveReview`** · `src/frontend/lib/factory-answers/answers.ts:180-192` · type · ×1 files · ×1 uses

```ts
export type WaveReview
```

**`WaveStage`** · `src/frontend/lib/factory-answers/answers.ts:133` · type · ×1 files · ×1 uses

```ts
export type WaveStage
```

**`WaveState`** · `src/frontend/lib/factory-answers/answers.ts:342` · type · ×1 files · ×1 uses

```ts
export type WaveState
```

**`WaveTable`** · `src/frontend/lib/factory-answers/answers.ts:483-495` · interface · ×1 files · ×3 uses

```ts
export interface WaveTable
```

**`WaveTableRow`** · `src/frontend/lib/factory-answers/answers.ts:446-466` · interface · ×1 files · ×5 uses

```ts
export interface WaveTableRow
```

One agent of a wave.

**`WavesListAnswer`** · `src/frontend/lib/factory-answers/answers.ts:712` · type · ×1 files · ×1 uses

```ts
export type WavesListAnswer
```

The answer of `waves.list`.
- `brainstormRef`: the brainstorm of the session `origin`; null without a brainstorm session's `origin`
- `brainstorm`: what `brainstormRef` names, in full; null with it, and in a `brief` answer
- `workspaces`: the open workspaces of the listing's repository, every open one without a repository
