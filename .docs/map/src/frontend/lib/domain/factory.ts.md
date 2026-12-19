# `src/frontend/lib/domain/factory.ts`

The factory core's JSON answers as `POST /api/factory/call` gives them, the backend's task preview, and the one cost…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPanel.tsx`](../../features/factory/AgentPanel.tsx.md)
- [`src/frontend/features/factory/AgentWindow.tsx`](../../features/factory/AgentWindow.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/PreviewPane.tsx`](../../features/factory/PreviewPane.tsx.md)
- [`src/frontend/features/factory/ReviewStep.tsx`](../../features/factory/ReviewStep.tsx.md)
- [`src/frontend/features/factory/TaskHandoff.tsx`](../../features/factory/TaskHandoff.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../features/factory/TaskTimeline.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/factory/WaveOutcome.tsx`](../../features/factory/WaveOutcome.tsx.md)
- [`src/frontend/features/factory/WaveTree.tsx`](../../features/factory/WaveTree.tsx.md)
- [`src/frontend/features/factory/states.ts`](../../features/factory/states.ts.md)
- [`src/frontend/features/factory/taskBrief.ts`](../../features/factory/taskBrief.ts.md)
- [`src/frontend/features/factory/usage.ts`](../../features/factory/usage.ts.md)
- [`src/frontend/features/factory/useFactoryRepos.ts`](../../features/factory/useFactoryRepos.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskDiff.ts`](../../features/factory/useTaskDiff.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](../../features/factory/useTaskTimeline.ts.md)
- [`src/frontend/features/factory/waveTree.ts`](../../features/factory/waveTree.ts.md)
- [`src/frontend/features/pi/FactoryRelease.tsx`](../../features/pi/FactoryRelease.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/agentsTable.ts`](../../features/pi/agentsTable.ts.md)
- [`src/frontend/features/pi/brainstormOverview.ts`](../../features/pi/brainstormOverview.ts.md)
- [`src/frontend/features/pi/decideInbox.ts`](../../features/pi/decideInbox.ts.md)
- [`src/frontend/features/pi/factoryDetail.ts`](../../features/pi/factoryDetail.ts.md)
- [`src/frontend/features/pi/factoryView.tsx`](../../features/pi/factoryView.tsx.md)
- [`src/frontend/features/pi/fastLaneCards.ts`](../../features/pi/fastLaneCards.ts.md)
- [`src/frontend/features/pi/subagents.ts`](../../features/pi/subagents.ts.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](../../features/pi/useBrainstorm.ts.md)
- [`src/frontend/features/pi/useFastLaneTasks.ts`](../../features/pi/useFastLaneTasks.ts.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](../../features/pi/useSessionWaves.ts.md)
- [`src/frontend/lib/backend/api/factory.ts`](../backend/api/factory.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](brainstorm.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](factoryAnswers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryTask`](#interface-FactoryTask) | interface | ×9 | ×29 | A task as every client sees it (the core's `TaskView`). | `src/frontend/lib/domain/factory.ts:171-208` |
| [`FactoryWave`](#interface-FactoryWave) | type | ×7 | ×13 | A wave as every client sees it: tasks on one branch, reviewed and merged as a whole. | `src/frontend/lib/domain/factory.ts:343` |
| [`FactoryTimelineEntry`](#interface-FactoryTimelineEntry) | type | ×5 | ×12 | One entry of a task's timeline (the core's `TimelineEntry`), discriminated on `kind`. | `src/frontend/lib/domain/factory.ts:322-324` |
| [`FactoryUsage`](#interface-FactoryUsage) | type | ×4 | ×8 | Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens. | `src/frontend/lib/domain/factory.ts:165` |
| [`concernsFactory`](#interface-concernsFactory) | function | ×4 | ×4 | Whether a pi-host `sessions_changed` notice may concern the factory: one of its paths lies under a `/factory/`… | `src/frontend/lib/domain/factory.ts:437-442` |
| [`formatCost`](#interface-formatCost) | function | ×4 | ×5 | Dollars, to the tenth of a cent below ten cents: a review on a small model costs less than one cent. | `src/frontend/lib/domain/factory.ts:482-484` |
| [`FactoryAgentRow`](#interface-FactoryAgentRow) | type | ×3 | ×8 | One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded. | `src/frontend/lib/domain/factory.ts:374` |
| [`FactoryListedTask`](#interface-FactoryListedTask) | type | ×3 | ×15 | The part of a `tasks.list` task the Plans tab reads (parsed by `parseFactoryAnswer("tasks.list")`). | `src/frontend/lib/domain/factory.ts:211-218` |
| [`FactoryPlan`](#interface-FactoryPlan) | type | ×3 | ×5 | `plans.get {plan: &lt;store>}`. | `src/frontend/lib/domain/factory.ts:404` |
| [`FactoryWaveList`](#interface-FactoryWaveList) | type | ×3 | ×9 | `waves.list`; `brainstorm` is null outside a factory session. | `src/frontend/lib/domain/factory.ts:390` |
| [`FactoryActions`](#interface-FactoryActions) | interface | ×2 | ×6 | `GET /api/factory/actions`: the core's `ACTIONS`. | `src/frontend/lib/domain/factory.ts:63-65` |
| [`FactoryPreview`](#interface-FactoryPreview) | interface | ×2 | ×7 |  | `src/frontend/lib/domain/factory.ts:254-258` |
| [`FactoryReleaseStatus`](#interface-FactoryReleaseStatus) | interface | ×2 | ×5 | `release.status`: the release the factory runs against its master, what runs, the last promotion. | `src/frontend/lib/domain/factory.ts:86-100` |
| [`FactoryRoundTrigger`](#interface-FactoryRoundTrigger) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:260` |
| [`FactoryTaskDiff`](#interface-FactoryTaskDiff) | interface | ×2 | ×4 | The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against where it… | `src/frontend/lib/domain/factory.ts:242-246` |
| [`FactoryTier`](#interface-FactoryTier) | type | ×2 | ×11 |  | `src/frontend/lib/domain/factory.ts:118` |
| [`FactoryTimelineData`](#interface-FactoryTimelineData) | interface | ×2 | ×5 | `data` of each timeline entry kind: the `factory-*` entry's data unchanged, the coder's and the user's text. | `src/frontend/lib/domain/factory.ts:282-317` |
| [`FactoryWaveDetail`](#interface-FactoryWaveDetail) | interface | ×2 | ×2 | `waves.get` answers `{ wave: FactoryWaveDetail }`. | `src/frontend/lib/domain/factory.ts:396-401` |
| [`FactoryWaveReview`](#interface-FactoryWaveReview) | type | ×2 | ×5 | One review of a wave's whole diff; its model is `agent.model`. | `src/frontend/lib/domain/factory.ts:339` |
| [`MaybeKnown`](#interface-MaybeKnown) | type | ×2 | ×4 | A cost, time or token count as the factory answers it: null or absent while unknown. | `src/frontend/lib/domain/factory.ts:472` |
| [`formatKnown`](#interface-formatKnown) | function | ×2 | ×4 | `format(value)`, or `UNKNOWN_MARK` for an unknown value. | `src/frontend/lib/domain/factory.ts:475-477` |
| [`waveStageLabel`](#interface-waveStageLabel) | function | ×2 | ×2 | A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it. | `src/frontend/lib/domain/factory.ts:428-431` |
| [`FACTORY_REPO`](#interface-FACTORY_REPO) | constant | ×1 | ×2 | The factory's own repository: `release.status` and `release.promote` compare and promote its master. | `src/frontend/lib/domain/factory.ts:68` |
| [`FACTORY_TIERS`](#interface-FACTORY_TIERS) | constant | ×1 | ×5 |  | `src/frontend/lib/domain/factory.ts:122` |
| [`FactoryActionName`](#interface-FactoryActionName) | type | ×1 | ×1 | Every action of the core, called as `callFactory(action, params)`. | `src/frontend/lib/domain/factory.ts:19-34` |
| [`FactoryConfig`](#interface-FactoryConfig) | interface | ×1 | ×2 | `config.get`: the repo's `factory.yaml`, or a draft of one with the files it was drawn from. | `src/frontend/lib/domain/factory.ts:155-160` |
| [`FactoryModelList`](#interface-FactoryModelList) | interface | ×1 | ×2 | `models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use. | `src/frontend/lib/domain/factory.ts:109-111` |
| [`FactoryOrchestrator`](#interface-FactoryOrchestrator) | type | ×1 | ×1 | A wave's orchestrator; `wave` (its wave's id) is its key. | `src/frontend/lib/domain/factory.ts:380` |
| [`FactoryParamSchema`](#interface-FactoryParamSchema) | interface | ×1 | ×1 | A JSON schema of one parameter of an action, the keys the core uses. | `src/frontend/lib/domain/factory.ts:45-52` |
| [`FactoryPlanSpecification`](#interface-FactoryPlanSpecification) | type | ×1 | ×1 | A specification of a plan with what it cost (dollars) and its waves' tags, oldest first. | `src/frontend/lib/domain/factory.ts:406` |
| [`FactoryPlanWave`](#interface-FactoryPlanWave) | type | ×1 | ×3 | A declared wave of a plan; `cost` in dollars. | `src/frontend/lib/domain/factory.ts:408` |
| [`FactoryPromotion`](#interface-FactoryPromotion) | interface | ×1 | ×1 | A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`). | `src/frontend/lib/domain/factory.ts:71-83` |
| [`FactoryRepoAdd`](#interface-FactoryRepoAdd) | interface | ×1 | ×1 | `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. | `src/frontend/lib/domain/factory.ts:103-106` |
| [`FactoryRepoSettings`](#interface-FactoryRepoSettings) | interface | ×1 | ×5 | `settings.get` and `settings.set`. | `src/frontend/lib/domain/factory.ts:148-152` |
| [`FactoryResolvedSettings`](#interface-FactoryResolvedSettings) | interface | ×1 | ×2 | A repo's settings over the defaults, with `preview`, which only gigachad reads (the core's `ResolvedSettings`). | `src/frontend/lib/domain/factory.ts:133-137` |
| [`FactoryRoles`](#interface-FactoryRoles) | type | ×1 | ×2 | The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. | `src/frontend/lib/domain/factory.ts:130` |
| [`FactoryStoredSettings`](#interface-FactoryStoredSettings) | type | ×1 | ×1 | What a repo's settings file holds: only the keys set (the core's `StoredSettings`). | `src/frontend/lib/domain/factory.ts:140-145` |
| [`FactoryTaskAction`](#interface-FactoryTaskAction) | type | ×1 | ×1 | The task actions the core would accept for a task now, as `FactoryTask.actions` lists them. | `src/frontend/lib/domain/factory.ts:42` |
| [`FactoryTaskCommand`](#interface-FactoryTaskCommand) | type | ×1 | ×3 | Transitions the core takes with the task id alone (`tasks.&lt;command>`). | `src/frontend/lib/domain/factory.ts:239` |
| [`FactoryTaskList`](#interface-FactoryTaskList) | interface | ×1 | ×3 | `tasks.list`. | `src/frontend/lib/domain/factory.ts:221-223` |
| [`FactoryTaskOverrides`](#interface-FactoryTaskOverrides) | type | ×1 | ×2 | Settings over the repo's stored ones for one new task. | `src/frontend/lib/domain/factory.ts:226` |
| [`FactoryTaskRemoval`](#interface-FactoryTaskRemoval) | interface | ×1 | ×1 | `tasks.remove`: the removed id and, under `force`, what work it dropped. | `src/frontend/lib/domain/factory.ts:249-252` |
| [`FactoryTaskStart`](#interface-FactoryTaskStart) | interface | ×1 | ×2 | The params of `tasks.start`. | `src/frontend/lib/domain/factory.ts:229-236` |
| [`FactoryTaskState`](#interface-FactoryTaskState) | type | ×1 | ×2 |  | `src/frontend/lib/domain/factory.ts:162` |
| [`FactoryTierModels`](#interface-FactoryTierModels) | type | ×1 | ×2 | The model (`provider/model`) of each tier. | `src/frontend/lib/domain/factory.ts:125` |
| [`FactoryTimeline`](#interface-FactoryTimeline) | interface | ×1 | ×1 | `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. | `src/frontend/lib/domain/factory.ts:327-330` |
| [`FactoryTree`](#interface-FactoryTree) | type | ×1 | ×1 | The factory tree, grouped by the factory. | `src/frontend/lib/domain/factory.ts:365` |
| [`FactoryVersioned`](#interface-FactoryVersioned) | type | ×1 | ×1 | An answer as this frontend reads it: without `version` it counts as 1 (contract answer-version), e.g. a copy stored… | `src/frontend/lib/domain/factory.ts:388` |
| [`FactoryWaveMessage`](#interface-FactoryWaveMessage) | interface | ×1 | ×1 | `waves.message {id: &lt;wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was… | `src/frontend/lib/domain/factory.ts:411-414` |
| [`FactoryWaveStage`](#interface-FactoryWaveStage) | type | ×1 | ×1 | Where a wave is: a rejected wave is `blocked` with reason `rejected`. | `src/frontend/lib/domain/factory.ts:333` |
| [`formatDuration`](#interface-formatDuration) | function | ×1 | ×1 | `42s`, `2m57s`, `1h05m`; whole seconds floored, negative as `0s`. | `src/frontend/lib/domain/factory.ts:487-498` |
| [`FACTORY_TREE_GROUPS`](#interface-FACTORY_TREE_GROUPS) | constant | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:371` |
| [`FactoryActionSpec`](#interface-FactoryActionSpec) | interface | ×0 | ×0 | One action of the core's `ACTIONS`: what it does, its parameters, whether it changes anything. | `src/frontend/lib/domain/factory.ts:55-60` |
| [`FactoryAgentContext`](#interface-FactoryAgentContext) | interface | ×0 | ×0 | One recorded launch of an agent; `cacheShare` 0..1 of its first request's input read from cache, null when unknown. | `src/frontend/lib/domain/factory.ts:455-460` |
| [`FactoryAgentFoot`](#interface-FactoryAgentFoot) | type | ×0 | ×0 | One sum per agent type of the agents table; `cost` in dollars, `time` in ms. | `src/frontend/lib/domain/factory.ts:376` |
| [`FactoryAgentLaunch`](#interface-FactoryAgentLaunch) | type | ×0 | ×0 | An agent's recorded launch: the tier picked, the model it resolved to, the thinking level. | `src/frontend/lib/domain/factory.ts:168` |
| [`FactoryAgentTable`](#interface-FactoryAgentTable) | type | ×0 | ×0 | `rows` oldest `started` first; `foot` one per type present. | `src/frontend/lib/domain/factory.ts:378` |
| [`FactoryArchitect`](#interface-FactoryArchitect) | type | ×0 | ×0 | A plan's architect. | `src/frontend/lib/domain/factory.ts:384` |
| [`FactoryArchitectTurn`](#interface-FactoryArchitectTurn) | type | ×0 | ×0 | One turn of a plan's architect. | `src/frontend/lib/domain/factory.ts:382` |
| [`FactoryContextPart`](#interface-FactoryContextPart) | interface | ×0 | ×0 | One part of a recorded first context: `stable` = system prompt part, else first message part; `tokens` = ceil(chars /… | `src/frontend/lib/domain/factory.ts:445-452` |
| [`FactoryContexts`](#interface-FactoryContexts) | interface | ×0 | ×0 | `contexts.get` (params `{agent: "&lt;type>:&lt;id>"}`): the agent's launches oldest first, [] when none was recorded. | `src/frontend/lib/domain/factory.ts:463-466` |
| [`FactoryErrorCode`](#interface-FactoryErrorCode) | type | ×0 | ×0 | Codes of a failed call, in its `detail.code`: the core's refusals and pi-host's own `factory_plugin_missing`. | `src/frontend/lib/domain/factory.ts:37-39` |
| [`FactoryGatePhase`](#interface-FactoryGatePhase) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:262` |
| [`FactoryPlanAgents`](#interface-FactoryPlanAgents) | type | ×0 | ×0 | A plan's own agents: its architect and its scouts. | `src/frontend/lib/domain/factory.ts:386` |
| [`FactoryPlanMap`](#interface-FactoryPlanMap) | type | ×0 | ×0 | A plan's map report: pages its stores delivered, hold and cited, and the overview writes. | `src/frontend/lib/domain/factory.ts:351` |
| [`FactoryPointsSummary`](#interface-FactoryPointsSummary) | type | ×0 | ×0 | A wave's open points: minors fixed and left, open points of the wave and of its plan. | `src/frontend/lib/domain/factory.ts:335` |
| [`FactoryReviewFinding`](#interface-FactoryReviewFinding) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:266-271` |
| [`FactoryReviewStatus`](#interface-FactoryReviewStatus) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:264` |
| [`FactoryReviewUsage`](#interface-FactoryReviewUsage) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:273-279` |
| [`FactoryRole`](#interface-FactoryRole) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:127` |
| [`FactoryScout`](#interface-FactoryScout) | type | ×0 | ×0 | A scout of a wave as a row of its view. | `src/frontend/lib/domain/factory.ts:341` |
| [`FactorySettings`](#interface-FactorySettings) | interface | ×0 | ×0 | The settings a task runs with (the core's `Settings`); each launch's model is recorded on its agent, not here. | `src/frontend/lib/domain/factory.ts:114-116` |
| [`FactoryTimelineKind`](#interface-FactoryTimelineKind) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:319` |
| [`FactoryTreeCount`](#interface-FactoryTreeCount) | type | ×0 | ×0 | How many of a row's tasks or a plan's specifications are done. | `src/frontend/lib/domain/factory.ts:349` |
| [`FactoryTreeDetail`](#interface-FactoryTreeDetail) | type | ×0 | ×0 | What a click on a tree row opens. | `src/frontend/lib/domain/factory.ts:353` |
| [`FactoryTreeGroup`](#interface-FactoryTreeGroup) | type | ×0 | ×0 | The groups of tree rows; `unknown` lists what the tree's numbers could not know. | `src/frontend/lib/domain/factory.ts:367` |
| [`FactoryTreeHeader`](#interface-FactoryTreeHeader) | type | ×0 | ×0 | The tree's sums: dollars and ms per done task of the averaged plans. | `src/frontend/lib/domain/factory.ts:357` |
| [`FactoryTreeMark`](#interface-FactoryTreeMark) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:347` |
| [`FactoryTreeRow`](#interface-FactoryTreeRow) | type | ×0 | ×0 | One row of the factory tree, computed by the factory; its `id` starts with its group and keys its open state. | `src/frontend/lib/domain/factory.ts:355` |
| [`FactoryTreeRowKind`](#interface-FactoryTreeRowKind) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:345` |
| [`FactoryTreeRowType`](#interface-FactoryTreeRowType) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:346` |
| [`FactoryWaveTask`](#interface-FactoryWaveTask) | type | ×0 | ×0 | One declared task of a wave and, once started, its task (`taskId`) and state (`pending` before the start). | `src/frontend/lib/domain/factory.ts:337` |
| [`FactoryWaveTaskReview`](#interface-FactoryWaveTaskReview) | type | ×0 | ×0 | A review of one task of a wave. | `src/frontend/lib/domain/factory.ts:393` |
| [`UNKNOWN_MARK`](#interface-UNKNOWN_MARK) | constant | ×0 | ×0 | What a view shows for a number the factory does not know: never 0. | `src/frontend/lib/domain/factory.ts:469` |

<a id="interface-FactoryTask"></a>

**`FactoryTask`** · `src/frontend/lib/domain/factory.ts:171-208` · interface · ×9 files · ×29 uses

```ts
export interface FactoryTask
```

A task as every client sees it (the core's `TaskView`).

<a id="interface-FactoryWave"></a>

**`FactoryWave`** · `src/frontend/lib/domain/factory.ts:343` · type · ×7 files · ×13 uses

```ts
export type FactoryWave
```

A wave as every client sees it: tasks on one branch, reviewed and merged as a whole.

<a id="interface-FactoryTimelineEntry"></a>

**`FactoryTimelineEntry`** · `src/frontend/lib/domain/factory.ts:322-324` · type · ×5 files · ×12 uses

```ts
export type FactoryTimelineEntry
```

One entry of a task's timeline (the core's `TimelineEntry`), discriminated on `kind`.

<a id="interface-FactoryUsage"></a>

**`FactoryUsage`** · `src/frontend/lib/domain/factory.ts:165` · type · ×4 files · ×8 uses

```ts
export type FactoryUsage
```

Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens.

<a id="interface-concernsFactory"></a>

**`concernsFactory`** · `src/frontend/lib/domain/factory.ts:437-442` · function · ×4 files · ×4 uses

```ts
export function concernsFactory(event: { type: string; sessionPaths?: unknown }): boolean
```

Whether a pi-host `sessions_changed` notice may concern the factory: one of its paths lies under a `/factory/`
directory (task and wave records, runner locks, task sessions), or it names none (pi-host could not tell what changed).

<a id="interface-formatCost"></a>

**`formatCost`** · `src/frontend/lib/domain/factory.ts:482-484` · function · ×4 files · ×5 uses

```ts
export function formatCost(dollars: MaybeKnown): string
```

Dollars, to the tenth of a cent below ten cents: a review on a small model costs less than one cent.

<a id="interface-FactoryAgentRow"></a>

**`FactoryAgentRow`** · `src/frontend/lib/domain/factory.ts:374` · type · ×3 files · ×8 uses

```ts
export type FactoryAgentRow
```

One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded.

<a id="interface-FactoryListedTask"></a>

**`FactoryListedTask`** · `src/frontend/lib/domain/factory.ts:211-218` · type · ×3 files · ×15 uses

```ts
export type FactoryListedTask
```

The part of a `tasks.list` task the Plans tab reads (parsed by `parseFactoryAnswer("tasks.list")`).

<a id="interface-FactoryPlan"></a>

**`FactoryPlan`** · `src/frontend/lib/domain/factory.ts:404` · type · ×3 files · ×5 uses

```ts
export type FactoryPlan
```

`plans.get {plan: <store>}`.

<a id="interface-FactoryWaveList"></a>

**`FactoryWaveList`** · `src/frontend/lib/domain/factory.ts:390` · type · ×3 files · ×9 uses

```ts
export type FactoryWaveList
```

`waves.list`; `brainstorm` is null outside a factory session.

<a id="interface-FactoryActions"></a>

**`FactoryActions`** · `src/frontend/lib/domain/factory.ts:63-65` · interface · ×2 files · ×6 uses

```ts
export interface FactoryActions
```

`GET /api/factory/actions`: the core's `ACTIONS`.

<a id="interface-FactoryPreview"></a>

**`FactoryPreview`** · `src/frontend/lib/domain/factory.ts:254-258` · interface · ×2 files · ×7 uses

```ts
export interface FactoryPreview
```

<a id="interface-FactoryReleaseStatus"></a>

**`FactoryReleaseStatus`** · `src/frontend/lib/domain/factory.ts:86-100` · interface · ×2 files · ×5 uses

```ts
export interface FactoryReleaseStatus
```

`release.status`: the release the factory runs against its master, what runs, the last promotion.

<a id="interface-FactoryRoundTrigger"></a>

**`FactoryRoundTrigger`** · `src/frontend/lib/domain/factory.ts:260` · type · ×2 files · ×2 uses

```ts
export type FactoryRoundTrigger
```

<a id="interface-FactoryTaskDiff"></a>

**`FactoryTaskDiff`** · `src/frontend/lib/domain/factory.ts:242-246` · interface · ×2 files · ×4 uses

```ts
export interface FactoryTaskDiff
```

The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against where it branched off its target.

<a id="interface-FactoryTier"></a>

**`FactoryTier`** · `src/frontend/lib/domain/factory.ts:118` · type · ×2 files · ×11 uses

```ts
export type FactoryTier
```

<a id="interface-FactoryTimelineData"></a>

**`FactoryTimelineData`** · `src/frontend/lib/domain/factory.ts:282-317` · interface · ×2 files · ×5 uses

```ts
export interface FactoryTimelineData
```

`data` of each timeline entry kind: the `factory-*` entry's data unchanged, the coder's and the user's text.

<a id="interface-FactoryWaveDetail"></a>

**`FactoryWaveDetail`** · `src/frontend/lib/domain/factory.ts:396-401` · interface · ×2 files · ×2 uses

```ts
export interface FactoryWaveDetail extends Omit<FactoryWave, "tasks">
```

`waves.get` answers `{ wave: FactoryWaveDetail }`.

<a id="interface-FactoryWaveReview"></a>

**`FactoryWaveReview`** · `src/frontend/lib/domain/factory.ts:339` · type · ×2 files · ×5 uses

```ts
export type FactoryWaveReview
```

One review of a wave's whole diff; its model is `agent.model`.

<a id="interface-MaybeKnown"></a>

**`MaybeKnown`** · `src/frontend/lib/domain/factory.ts:472` · type · ×2 files · ×4 uses

```ts
export type MaybeKnown
```

A cost, time or token count as the factory answers it: null or absent while unknown.

<a id="interface-formatKnown"></a>

**`formatKnown`** · `src/frontend/lib/domain/factory.ts:475-477` · function · ×2 files · ×4 uses

```ts
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string
```

`format(value)`, or `UNKNOWN_MARK` for an unknown value.

<a id="interface-waveStageLabel"></a>

**`waveStageLabel`** · `src/frontend/lib/domain/factory.ts:428-431` · function · ×2 files · ×2 uses

```ts
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string
```

A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it.

<a id="interface-FACTORY_REPO"></a>

**`FACTORY_REPO`** · `src/frontend/lib/domain/factory.ts:68` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_REPO
```

The factory's own repository: `release.status` and `release.promote` compare and promote its master.

<a id="interface-FACTORY_TIERS"></a>

**`FACTORY_TIERS`** · `src/frontend/lib/domain/factory.ts:122` · constant · ×1 files · ×5 uses

```ts
export const FACTORY_TIERS
```

<a id="interface-FactoryActionName"></a>

**`FactoryActionName`** · `src/frontend/lib/domain/factory.ts:19-34` · type · ×1 files · ×1 uses

```ts
export type FactoryActionName
```

Every action of the core, called as `callFactory(action, params)`.

<a id="interface-FactoryConfig"></a>

**`FactoryConfig`** · `src/frontend/lib/domain/factory.ts:155-160` · interface · ×1 files · ×2 uses

```ts
export interface FactoryConfig
```

`config.get`: the repo's `factory.yaml`, or a draft of one with the files it was drawn from.

<a id="interface-FactoryModelList"></a>

**`FactoryModelList`** · `src/frontend/lib/domain/factory.ts:109-111` · interface · ×1 files · ×2 uses

```ts
export interface FactoryModelList
```

`models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use.

<a id="interface-FactoryOrchestrator"></a>

**`FactoryOrchestrator`** · `src/frontend/lib/domain/factory.ts:380` · type · ×1 files · ×1 uses

```ts
export type FactoryOrchestrator
```

A wave's orchestrator; `wave` (its wave's id) is its key.

<a id="interface-FactoryParamSchema"></a>

**`FactoryParamSchema`** · `src/frontend/lib/domain/factory.ts:45-52` · interface · ×1 files · ×1 uses

```ts
export interface FactoryParamSchema
```

A JSON schema of one parameter of an action, the keys the core uses.

<a id="interface-FactoryPlanSpecification"></a>

**`FactoryPlanSpecification`** · `src/frontend/lib/domain/factory.ts:406` · type · ×1 files · ×1 uses

```ts
export type FactoryPlanSpecification
```

A specification of a plan with what it cost (dollars) and its waves' tags, oldest first.

<a id="interface-FactoryPlanWave"></a>

**`FactoryPlanWave`** · `src/frontend/lib/domain/factory.ts:408` · type · ×1 files · ×3 uses

```ts
export type FactoryPlanWave
```

A declared wave of a plan; `cost` in dollars.

<a id="interface-FactoryPromotion"></a>

**`FactoryPromotion`** · `src/frontend/lib/domain/factory.ts:71-83` · interface · ×1 files · ×1 uses

```ts
export interface FactoryPromotion
```

A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`).

<a id="interface-FactoryRepoAdd"></a>

**`FactoryRepoAdd`** · `src/frontend/lib/domain/factory.ts:103-106` · interface · ×1 files · ×1 uses

```ts
export interface FactoryRepoAdd
```

`repos.add`: the repo it registered (the primary checkout of the path given) and every registered one.

<a id="interface-FactoryRepoSettings"></a>

**`FactoryRepoSettings`** · `src/frontend/lib/domain/factory.ts:148-152` · interface · ×1 files · ×5 uses

```ts
export interface FactoryRepoSettings
```

`settings.get` and `settings.set`.

<a id="interface-FactoryResolvedSettings"></a>

**`FactoryResolvedSettings`** · `src/frontend/lib/domain/factory.ts:133-137` · interface · ×1 files · ×2 uses

```ts
export interface FactoryResolvedSettings extends Pick<FactorySettings, "maxRounds">
```

A repo's settings over the defaults, with `preview`, which only gigachad reads (the core's `ResolvedSettings`).

<a id="interface-FactoryRoles"></a>

**`FactoryRoles`** · `src/frontend/lib/domain/factory.ts:130` · type · ×1 files · ×2 uses

```ts
export type FactoryRoles
```

The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default.

<a id="interface-FactoryStoredSettings"></a>

**`FactoryStoredSettings`** · `src/frontend/lib/domain/factory.ts:140-145` · type · ×1 files · ×1 uses

```ts
export type FactoryStoredSettings
```

What a repo's settings file holds: only the keys set (the core's `StoredSettings`).

<a id="interface-FactoryTaskAction"></a>

**`FactoryTaskAction`** · `src/frontend/lib/domain/factory.ts:42` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskAction
```

The task actions the core would accept for a task now, as `FactoryTask.actions` lists them.

<a id="interface-FactoryTaskCommand"></a>

**`FactoryTaskCommand`** · `src/frontend/lib/domain/factory.ts:239` · type · ×1 files · ×3 uses

```ts
export type FactoryTaskCommand
```

Transitions the core takes with the task id alone (`tasks.<command>`).

<a id="interface-FactoryTaskList"></a>

**`FactoryTaskList`** · `src/frontend/lib/domain/factory.ts:221-223` · interface · ×1 files · ×3 uses

```ts
export interface FactoryTaskList
```

`tasks.list`.

<a id="interface-FactoryTaskOverrides"></a>

**`FactoryTaskOverrides`** · `src/frontend/lib/domain/factory.ts:226` · type · ×1 files · ×2 uses

```ts
export type FactoryTaskOverrides
```

Settings over the repo's stored ones for one new task.

<a id="interface-FactoryTaskRemoval"></a>

**`FactoryTaskRemoval`** · `src/frontend/lib/domain/factory.ts:249-252` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTaskRemoval
```

`tasks.remove`: the removed id and, under `force`, what work it dropped.

<a id="interface-FactoryTaskStart"></a>

**`FactoryTaskStart`** · `src/frontend/lib/domain/factory.ts:229-236` · interface · ×1 files · ×2 uses

```ts
export interface FactoryTaskStart
```

The params of `tasks.start`.

<a id="interface-FactoryTaskState"></a>

**`FactoryTaskState`** · `src/frontend/lib/domain/factory.ts:162` · type · ×1 files · ×2 uses

```ts
export type FactoryTaskState
```

<a id="interface-FactoryTierModels"></a>

**`FactoryTierModels`** · `src/frontend/lib/domain/factory.ts:125` · type · ×1 files · ×2 uses

```ts
export type FactoryTierModels
```

The model (`provider/model`) of each tier.

<a id="interface-FactoryTimeline"></a>

**`FactoryTimeline`** · `src/frontend/lib/domain/factory.ts:327-330` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTimeline
```

`tasks.timeline`: the entries after `since`, `next` the cursor for the following read.

<a id="interface-FactoryTree"></a>

**`FactoryTree`** · `src/frontend/lib/domain/factory.ts:365` · type · ×1 files · ×1 uses

```ts
export type FactoryTree
```

The factory tree, grouped by the factory.

- `now`: work at it or waiting for a ruling, what needs the supervisor first; empty: the factory is idle
- `plans`: the brainstorm row, then each open plan with its architect, scouts and waves
- `history`: closed rows, newest end first

<a id="interface-FactoryVersioned"></a>

**`FactoryVersioned`** · `src/frontend/lib/domain/factory.ts:388` · type · ×1 files · ×1 uses

```ts
export type FactoryVersioned<Answer extends { version: number }>
```

An answer as this frontend reads it: without `version` it counts as 1 (contract answer-version), e.g. a copy stored before it.

<a id="interface-FactoryWaveMessage"></a>

**`FactoryWaveMessage`** · `src/frontend/lib/domain/factory.ts:411-414` · interface · ×1 files · ×1 uses

```ts
export interface FactoryWaveMessage
```

`waves.message {id: <wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was open.

<a id="interface-FactoryWaveStage"></a>

**`FactoryWaveStage`** · `src/frontend/lib/domain/factory.ts:333` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveStage
```

Where a wave is: a rejected wave is `blocked` with reason `rejected`.

<a id="interface-formatDuration"></a>

**`formatDuration`** · `src/frontend/lib/domain/factory.ts:487-498` · function · ×1 files · ×1 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

`42s`, `2m57s`, `1h05m`; whole seconds floored, negative as `0s`.

<a id="interface-FACTORY_TREE_GROUPS"></a>

**`FACTORY_TREE_GROUPS`** · `src/frontend/lib/domain/factory.ts:371` · constant · ×0 files · ×0 uses

```ts
export const FACTORY_TREE_GROUPS
```

<a id="interface-FactoryActionSpec"></a>

**`FactoryActionSpec`** · `src/frontend/lib/domain/factory.ts:55-60` · interface · ×0 files · ×0 uses

```ts
export interface FactoryActionSpec
```

One action of the core's `ACTIONS`: what it does, its parameters, whether it changes anything.

<a id="interface-FactoryAgentContext"></a>

**`FactoryAgentContext`** · `src/frontend/lib/domain/factory.ts:455-460` · interface · ×0 files · ×0 uses

```ts
export interface FactoryAgentContext
```

One recorded launch of an agent; `cacheShare` 0..1 of its first request's input read from cache, null when unknown.

<a id="interface-FactoryAgentFoot"></a>

**`FactoryAgentFoot`** · `src/frontend/lib/domain/factory.ts:376` · type · ×0 files · ×0 uses

```ts
export type FactoryAgentFoot
```

One sum per agent type of the agents table; `cost` in dollars, `time` in ms.

<a id="interface-FactoryAgentLaunch"></a>

**`FactoryAgentLaunch`** · `src/frontend/lib/domain/factory.ts:168` · type · ×0 files · ×0 uses

```ts
export type FactoryAgentLaunch
```

An agent's recorded launch: the tier picked, the model it resolved to, the thinking level.

<a id="interface-FactoryAgentTable"></a>

**`FactoryAgentTable`** · `src/frontend/lib/domain/factory.ts:378` · type · ×0 files · ×0 uses

```ts
export type FactoryAgentTable
```

`rows` oldest `started` first; `foot` one per type present.

<a id="interface-FactoryArchitect"></a>

**`FactoryArchitect`** · `src/frontend/lib/domain/factory.ts:384` · type · ×0 files · ×0 uses

```ts
export type FactoryArchitect
```

A plan's architect.

<a id="interface-FactoryArchitectTurn"></a>

**`FactoryArchitectTurn`** · `src/frontend/lib/domain/factory.ts:382` · type · ×0 files · ×0 uses

```ts
export type FactoryArchitectTurn
```

One turn of a plan's architect.

<a id="interface-FactoryContextPart"></a>

**`FactoryContextPart`** · `src/frontend/lib/domain/factory.ts:445-452` · interface · ×0 files · ×0 uses

```ts
export interface FactoryContextPart
```

One part of a recorded first context: `stable` = system prompt part, else first message part; `tokens` = ceil(chars / 4).

<a id="interface-FactoryContexts"></a>

**`FactoryContexts`** · `src/frontend/lib/domain/factory.ts:463-466` · interface · ×0 files · ×0 uses

```ts
export interface FactoryContexts
```

`contexts.get` (params `{agent: "<type>:<id>"}`): the agent's launches oldest first, [] when none was recorded.

<a id="interface-FactoryErrorCode"></a>

**`FactoryErrorCode`** · `src/frontend/lib/domain/factory.ts:37-39` · type · ×0 files · ×0 uses

```ts
export type FactoryErrorCode
```

Codes of a failed call, in its `detail.code`: the core's refusals and pi-host's own `factory_plugin_missing`.

<a id="interface-FactoryGatePhase"></a>

**`FactoryGatePhase`** · `src/frontend/lib/domain/factory.ts:262` · type · ×0 files · ×0 uses

```ts
export type FactoryGatePhase
```

<a id="interface-FactoryPlanAgents"></a>

**`FactoryPlanAgents`** · `src/frontend/lib/domain/factory.ts:386` · type · ×0 files · ×0 uses

```ts
export type FactoryPlanAgents
```

A plan's own agents: its architect and its scouts.

<a id="interface-FactoryPlanMap"></a>

**`FactoryPlanMap`** · `src/frontend/lib/domain/factory.ts:351` · type · ×0 files · ×0 uses

```ts
export type FactoryPlanMap
```

A plan's map report: pages its stores delivered, hold and cited, and the overview writes.

<a id="interface-FactoryPointsSummary"></a>

**`FactoryPointsSummary`** · `src/frontend/lib/domain/factory.ts:335` · type · ×0 files · ×0 uses

```ts
export type FactoryPointsSummary
```

A wave's open points: minors fixed and left, open points of the wave and of its plan.

<a id="interface-FactoryReviewFinding"></a>

**`FactoryReviewFinding`** · `src/frontend/lib/domain/factory.ts:266-271` · interface · ×0 files · ×0 uses

```ts
export interface FactoryReviewFinding
```

<a id="interface-FactoryReviewStatus"></a>

**`FactoryReviewStatus`** · `src/frontend/lib/domain/factory.ts:264` · type · ×0 files · ×0 uses

```ts
export type FactoryReviewStatus
```

<a id="interface-FactoryReviewUsage"></a>

**`FactoryReviewUsage`** · `src/frontend/lib/domain/factory.ts:273-279` · interface · ×0 files · ×0 uses

```ts
export interface FactoryReviewUsage
```

<a id="interface-FactoryRole"></a>

**`FactoryRole`** · `src/frontend/lib/domain/factory.ts:127` · type · ×0 files · ×0 uses

```ts
export type FactoryRole
```

<a id="interface-FactoryScout"></a>

**`FactoryScout`** · `src/frontend/lib/domain/factory.ts:341` · type · ×0 files · ×0 uses

```ts
export type FactoryScout
```

A scout of a wave as a row of its view.

<a id="interface-FactorySettings"></a>

**`FactorySettings`** · `src/frontend/lib/domain/factory.ts:114-116` · interface · ×0 files · ×0 uses

```ts
export interface FactorySettings
```

The settings a task runs with (the core's `Settings`); each launch's model is recorded on its agent, not here.

<a id="interface-FactoryTimelineKind"></a>

**`FactoryTimelineKind`** · `src/frontend/lib/domain/factory.ts:319` · type · ×0 files · ×0 uses

```ts
export type FactoryTimelineKind
```

<a id="interface-FactoryTreeCount"></a>

**`FactoryTreeCount`** · `src/frontend/lib/domain/factory.ts:349` · type · ×0 files · ×0 uses

```ts
export type FactoryTreeCount
```

How many of a row's tasks or a plan's specifications are done.

<a id="interface-FactoryTreeDetail"></a>

**`FactoryTreeDetail`** · `src/frontend/lib/domain/factory.ts:353` · type · ×0 files · ×0 uses

```ts
export type FactoryTreeDetail
```

What a click on a tree row opens.

<a id="interface-FactoryTreeGroup"></a>

**`FactoryTreeGroup`** · `src/frontend/lib/domain/factory.ts:367` · type · ×0 files · ×0 uses

```ts
export type FactoryTreeGroup
```

The groups of tree rows; `unknown` lists what the tree's numbers could not know.

<a id="interface-FactoryTreeHeader"></a>

**`FactoryTreeHeader`** · `src/frontend/lib/domain/factory.ts:357` · type · ×0 files · ×0 uses

```ts
export type FactoryTreeHeader
```

The tree's sums: dollars and ms per done task of the averaged plans.

<a id="interface-FactoryTreeMark"></a>

**`FactoryTreeMark`** · `src/frontend/lib/domain/factory.ts:347` · type · ×0 files · ×0 uses

```ts
export type FactoryTreeMark
```

<a id="interface-FactoryTreeRow"></a>

**`FactoryTreeRow`** · `src/frontend/lib/domain/factory.ts:355` · type · ×0 files · ×0 uses

```ts
export type FactoryTreeRow
```

One row of the factory tree, computed by the factory; its `id` starts with its group and keys its open state.

<a id="interface-FactoryTreeRowKind"></a>

**`FactoryTreeRowKind`** · `src/frontend/lib/domain/factory.ts:345` · type · ×0 files · ×0 uses

```ts
export type FactoryTreeRowKind
```

<a id="interface-FactoryTreeRowType"></a>

**`FactoryTreeRowType`** · `src/frontend/lib/domain/factory.ts:346` · type · ×0 files · ×0 uses

```ts
export type FactoryTreeRowType
```

<a id="interface-FactoryWaveTask"></a>

**`FactoryWaveTask`** · `src/frontend/lib/domain/factory.ts:337` · type · ×0 files · ×0 uses

```ts
export type FactoryWaveTask
```

One declared task of a wave and, once started, its task (`taskId`) and state (`pending` before the start).

<a id="interface-FactoryWaveTaskReview"></a>

**`FactoryWaveTaskReview`** · `src/frontend/lib/domain/factory.ts:393` · type · ×0 files · ×0 uses

```ts
export type FactoryWaveTaskReview
```

A review of one task of a wave.

<a id="interface-UNKNOWN_MARK"></a>

**`UNKNOWN_MARK`** · `src/frontend/lib/domain/factory.ts:469` · constant · ×0 files · ×0 uses

```ts
export const UNKNOWN_MARK
```

What a view shows for a number the factory does not know: never 0.
