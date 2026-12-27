# `src/frontend/lib/domain/factory.ts`

Types of everything the agent factory answers, plus the shared figure formats and state words of its views

The agent factory runs coding agents on tasks, grouped into waves and plans; the frontend calls its actions through one route of the backend. This file gives its actions, answers and settings the names all factory views use. The formatters and state words live here because the agent tab's code may import only the panel of the factory feature, yet must show costs, times, tokens and states as the factory screens do.

Consumes:
- The factory release's published types (committed copy in `lib/factory-answers`) for tasks, timeline entries, settings, release status, waves, plans and their enumerations
- The generated union of action names in `lib/factory-answers/action-names`
- The generated API schema for the backend's task preview route

Provides:
- `Factory*` aliases of the published types, with the timeline values only an older factory stored added
- A listed task as its row (`FactoryTask`), all the answer parser checks, apart from the whole one of `tasks.get` (`FactoryTaskDetail`)
- A wave's row with the fields the board needs and an older factory lacks (`FactoryBoardWave`)
- The one cost, duration and token format of the factory views; an unknown number shows as `?`
- The words for each task state, and their lower-case form for compact views
- The label of a wave's stage, with interruption and block reason

Invariants:
- Shapes the release publishes are aliases of it, never copies; a value only an older factory sends is added and named as such
- Only types are imported from the factory package, so the bundle carries nothing of the release
- A null or absent cost, time or token count means unknown and must never be shown as 0
- Branch, session and last message are typed only on the answer of `tasks.get`: a row lacks them

Facts:
- Answers the release does not publish (settings and config answers, repo and model lists, task start and removal, wave detail and wave message) are hand-written: no type check catches their drift
- Older factories stored the `hooks` round trigger and gate phase and the `timeout` review status
- `FACTORY_REPO` is a fixed absolute path on the owner's machine
- A rejected wave has the stage `blocked` with the reason `rejected`
- A client offers exactly the actions a task lists in `actions`; the core decides what is allowed now
- An answer without `version` counts as version 1
- Costs below one cent show four decimals, others two
- Durations round to whole seconds below a minute, then read like `12m 34s` or `1h 5m`

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/factory-answers/action-names.ts`](../factory-answers/action-names.ts.md)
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
- [`src/frontend/features/factory/factoryDetail.ts`](../../features/factory/factoryDetail.ts.md)
- [`src/frontend/features/factory/panel/AgentLine.tsx`](../../features/factory/panel/AgentLine.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](../../features/factory/panel/BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](../../features/factory/panel/FactoryRelease.tsx.md)
- [`src/frontend/features/factory/panel/InsightBlockers.tsx`](../../features/factory/panel/InsightBlockers.tsx.md)
- [`src/frontend/features/factory/panel/InsightContext.tsx`](../../features/factory/panel/InsightContext.tsx.md)
- [`src/frontend/features/factory/panel/InsightRuntime.tsx`](../../features/factory/panel/InsightRuntime.tsx.md)
- [`src/frontend/features/factory/panel/InsightSpecifications.tsx`](../../features/factory/panel/InsightSpecifications.tsx.md)
- [`src/frontend/features/factory/panel/InsightStandstills.tsx`](../../features/factory/panel/InsightStandstills.tsx.md)
- [`src/frontend/features/factory/panel/InsightSummary.tsx`](../../features/factory/panel/InsightSummary.tsx.md)
- [`src/frontend/features/factory/panel/InsightSwimlanes.tsx`](../../features/factory/panel/InsightSwimlanes.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../features/factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](../../features/factory/panel/WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](../../features/factory/panel/brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](../../features/factory/panel/fastLaneCards.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`](../../features/factory/panel/planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](../../features/factory/panel/planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupForm.tsx`](../../features/factory/panel/setup/FactorySetupForm.tsx.md)
- [`src/frontend/features/factory/panel/setup/setupValues.ts`](../../features/factory/panel/setup/setupValues.ts.md)
- [`src/frontend/features/factory/panel/useFastLaneTasks.ts`](../../features/factory/panel/useFastLaneTasks.ts.md)
- [`src/frontend/features/factory/panel/useSessionWaves.ts`](../../features/factory/panel/useSessionWaves.ts.md)
- [`src/frontend/features/factory/panel/waveAnalytics.ts`](../../features/factory/panel/waveAnalytics.ts.md)
- [`src/frontend/features/factory/states.ts`](../../features/factory/states.ts.md)
- [`src/frontend/features/factory/taskBrief.ts`](../../features/factory/taskBrief.ts.md)
- [`src/frontend/features/factory/taskReview.ts`](../../features/factory/taskReview.ts.md)
- [`src/frontend/features/factory/usage.ts`](../../features/factory/usage.ts.md)
- [`src/frontend/features/factory/useFactoryRepos.ts`](../../features/factory/useFactoryRepos.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](../../features/factory/useTaskTimeline.ts.md)
- [`src/frontend/features/factory/waveTree.ts`](../../features/factory/waveTree.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](../../features/mobile/factory/FactoryRows.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../../features/mobile/factory/WaveScreen.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](../../features/pi/FactoryCard.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/factoryView.tsx`](../../features/pi/factoryView.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../../features/pi/useThreadFactory.tsx.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../../features/pi/useThreadWork.ts.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](../../features/threads/useSupervisedWork.ts.md)
- [`src/frontend/lib/client/api/factory.ts`](../client/api/factory.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](brainstorm.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](factoryAnswers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formatCost`](#interface-formatCost) | function | ×16 | ×25 | `$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two. | `src/frontend/lib/domain/factory.ts:264-266` |
| [`formatDuration`](#interface-formatDuration) | function | ×15 | ×32 | `42s`, `12m 34s`, `1h 5m`. | `src/frontend/lib/domain/factory.ts:277-284` |
| [`FactoryTask`](#interface-FactoryTask) | type | ×12 | ×40 | A task as a list shows it: a row of `tasks.list`, all its parser checks. The whole tasks an older factory lists are… | `src/frontend/lib/domain/factory.ts:116` |
| [`formatTokens`](#interface-formatTokens) | function | ×7 | ×15 | `950`, `48.2k`, `3.1M`. | `src/frontend/lib/domain/factory.ts:269-274` |
| [`FactoryBoardWave`](#interface-FactoryBoardWave) | type | ×5 | ×16 | A row of the board's waves, with the fields the row of an older factory lacks. | `src/frontend/lib/domain/factory.ts:205` |
| [`FactoryAgentRow`](#interface-FactoryAgentRow) | type | ×4 | ×6 | One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded. | `src/frontend/lib/domain/factory.ts:195` |
| [`FactoryTimelineEntry`](#interface-FactoryTimelineEntry) | type | ×4 | ×8 | One entry of a task's timeline, discriminated on `kind`. | `src/frontend/lib/domain/factory.ts:166-168` |
| [`FactoryUsage`](#interface-FactoryUsage) | type | ×4 | ×8 | Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens. | `src/frontend/lib/domain/factory.ts:110` |
| [`FactoryWaveDetail`](#interface-FactoryWaveDetail) | interface | ×4 | ×6 | `waves.get` answers `{ wave: FactoryWaveDetail }`. | `src/frontend/lib/domain/factory.ts:213-218` |
| [`FactoryWaveRow`](#interface-FactoryWaveRow) | type | ×4 | ×9 | A wave as one line of a listing, part `waveRows` of `waves.list`. | `src/frontend/lib/domain/factory.ts:203` |
| [`TASK_STATE_LABELS`](#interface-TASK_STATE_LABELS) | constant | ×4 | ×5 |  | `src/frontend/lib/domain/factory.ts:89-100` |
| [`waveStageLabel`](#interface-waveStageLabel) | function | ×4 | ×4 | A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it. | `src/frontend/lib/domain/factory.ts:245-248` |
| [`FactoryPlan`](#interface-FactoryPlan) | type | ×3 | ×5 | `plans.get {plan: &lt;store>}`. | `src/frontend/lib/domain/factory.ts:221` |
| [`FactoryTaskDetail`](#interface-FactoryTaskDetail) | type | ×3 | ×5 | `tasks.get`: the whole task, also a row of it. | `src/frontend/lib/domain/factory.ts:118` |
| [`compactStateLabel`](#interface-compactStateLabel) | function | ×3 | ×4 | A task state's words in lower case for compact views; text that names no task state stays as it is. | `src/frontend/lib/domain/factory.ts:105-107` |
| [`ConfigForm`](../factory-answers/answers.ts.md#interface-ConfigForm) | re-export | ×2 | ×5 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:77` |
| [`FactoryPreview`](#interface-FactoryPreview) | type | ×2 | ×4 |  | `src/frontend/lib/domain/factory.ts:147` |
| [`FactoryPromotion`](#interface-FactoryPromotion) | type | ×2 | ×2 | A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`). | `src/frontend/lib/domain/factory.ts:33` |
| [`FactoryReleaseStatus`](#interface-FactoryReleaseStatus) | type | ×2 | ×4 | `release.status`: the release the factory runs against its master, what runs, the last promotion. | `src/frontend/lib/domain/factory.ts:35` |
| [`FactoryRoundTrigger`](#interface-FactoryRoundTrigger) | type | ×2 | ×2 | What opened a round; `hooks` only in rounds an older factory stored. | `src/frontend/lib/domain/factory.ts:150` |
| [`FactoryTier`](#interface-FactoryTier) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:51` |
| [`FactoryTimelineData`](#interface-FactoryTimelineData) | type | ×2 | ×5 | `data` of each timeline entry kind, with the values only an older factory stored. | `src/frontend/lib/domain/factory.ts:157-161` |
| [`FactoryWave`](#interface-FactoryWave) | type | ×2 | ×2 | A wave as every client sees it: tasks on one branch, reviewed and merged as a whole. | `src/frontend/lib/domain/factory.ts:183` |
| [`FactoryWaveList`](#interface-FactoryWaveList) | type | ×2 | ×2 | `waves.list`; `brainstorm` is null outside a factory session. | `src/frontend/lib/domain/factory.ts:201` |
| [`FactoryWaveListParts`](#interface-FactoryWaveListParts) | type | ×2 | ×6 | `waves.list` read with `parts`: only the parts asked for are there. | `src/frontend/lib/domain/factory.ts:207` |
| [`FormChange`](../factory-answers/answers.ts.md#interface-FormChange) | re-export | ×2 | ×2 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:77` |
| [`ShownField`](../factory-answers/answers.ts.md#interface-ShownField) | re-export | ×2 | ×7 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:77` |
| [`FACTORY_REPO`](#interface-FACTORY_REPO) | constant | ×1 | ×2 | The factory's own repository: `release.status` and `release.promote` compare and promote its master. | `src/frontend/lib/domain/factory.ts:30` |
| [`FACTORY_TIERS`](#interface-FACTORY_TIERS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:55` |
| [`FactoryActionName`](../factory-answers/action-names.ts.md#interface-FactoryActionName) | re-export | ×1 | ×2 | from src/frontend/lib/factory-answers/action-names.ts | `src/frontend/lib/domain/factory.ts:24` |
| [`FactoryConfig`](#interface-FactoryConfig) | interface | ×1 | ×2 | `config.get`: whether the repo has a `factory.yaml`. | `src/frontend/lib/domain/factory.ts:80-82` |
| [`FactoryModelList`](#interface-FactoryModelList) | interface | ×1 | ×2 | `models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use. | `src/frontend/lib/domain/factory.ts:44-46` |
| [`FactoryOrchestrator`](#interface-FactoryOrchestrator) | type | ×1 | ×1 | A wave's orchestrator; `wave` (its wave's id) is its key. | `src/frontend/lib/domain/factory.ts:197` |
| [`FactoryPlanSpecification`](#interface-FactoryPlanSpecification) | type | ×1 | ×1 | A specification of a plan with what it cost (dollars) and its waves' tags, oldest first. | `src/frontend/lib/domain/factory.ts:223` |
| [`FactoryPlanWave`](#interface-FactoryPlanWave) | type | ×1 | ×3 | A declared wave of a plan; `cost` in dollars. | `src/frontend/lib/domain/factory.ts:225` |
| [`FactoryRepoAdd`](#interface-FactoryRepoAdd) | interface | ×1 | ×1 | `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. | `src/frontend/lib/domain/factory.ts:38-41` |
| [`FactoryRepoSettings`](#interface-FactoryRepoSettings) | interface | ×1 | ×6 | `settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`. | `src/frontend/lib/domain/factory.ts:69-74` |
| [`FactoryResolvedSettings`](#interface-FactoryResolvedSettings) | type | ×1 | ×2 | A repo's settings over the defaults, with `preview`, which only gigachad reads. | `src/frontend/lib/domain/factory.ts:64` |
| [`FactoryRoles`](#interface-FactoryRoles) | type | ×1 | ×2 | The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. | `src/frontend/lib/domain/factory.ts:61` |
| [`FactoryShownState`](#interface-FactoryShownState) | type | ×1 | ×6 | A task's state as shown: one of the factory's, or `starting` (none yet), `interrupted` or `unknown`. | `src/frontend/lib/domain/factory.ts:87` |
| [`FactoryTaskAction`](#interface-FactoryTaskAction) | type | ×1 | ×1 | The task actions the core would accept for a task now, as `FactoryTask.actions` lists them. | `src/frontend/lib/domain/factory.ts:27` |
| [`FactoryTaskCommand`](#interface-FactoryTaskCommand) | type | ×1 | ×3 | Transitions the core takes with the task id alone (`tasks.&lt;command>`). | `src/frontend/lib/domain/factory.ts:139` |
| [`FactoryTaskList`](#interface-FactoryTaskList) | interface | ×1 | ×3 | `tasks.list`. | `src/frontend/lib/domain/factory.ts:121-123` |
| [`FactoryTaskOverrides`](#interface-FactoryTaskOverrides) | type | ×1 | ×2 | Settings over the repo's stored ones for one new task. | `src/frontend/lib/domain/factory.ts:126` |
| [`FactoryTaskRemoval`](#interface-FactoryTaskRemoval) | interface | ×1 | ×1 | `tasks.remove`: the removed id and, under `force`, what work it dropped. | `src/frontend/lib/domain/factory.ts:142-145` |
| [`FactoryTaskStart`](#interface-FactoryTaskStart) | interface | ×1 | ×3 | The params of `tasks.start`. | `src/frontend/lib/domain/factory.ts:129-136` |
| [`FactoryTaskState`](#interface-FactoryTaskState) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:84` |
| [`FactoryTierModels`](#interface-FactoryTierModels) | type | ×1 | ×2 | The model (`provider/model`) of each tier. | `src/frontend/lib/domain/factory.ts:58` |
| [`FactoryTimeline`](#interface-FactoryTimeline) | interface | ×1 | ×1 | `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. | `src/frontend/lib/domain/factory.ts:171-174` |
| [`FactoryVersioned`](#interface-FactoryVersioned) | type | ×1 | ×1 | An answer as this frontend reads it: without `version` it counts as 1 (contract answer-version), e.g. a copy stored… | `src/frontend/lib/domain/factory.ts:199` |
| [`FactoryWaveMessage`](#interface-FactoryWaveMessage) | interface | ×1 | ×1 | `waves.message {id: &lt;wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was… | `src/frontend/lib/domain/factory.ts:228-231` |
| [`FactoryWaveReview`](#interface-FactoryWaveReview) | type | ×1 | ×3 | One review of a wave's whole diff; its model is `agent.model`. | `src/frontend/lib/domain/factory.ts:181` |
| [`FactoryWaveStage`](#interface-FactoryWaveStage) | type | ×1 | ×1 | Where a wave is: a rejected wave is `blocked` with reason `rejected`. | `src/frontend/lib/domain/factory.ts:177` |
| [`FactoryWaveTask`](#interface-FactoryWaveTask) | type | ×1 | ×1 | One declared task of a wave and, once started, its task (`taskId`) and state (`pending` before the start). | `src/frontend/lib/domain/factory.ts:179` |
| [`MaybeKnown`](#interface-MaybeKnown) | type | ×1 | ×1 | A cost, time or token count as the factory answers it: null or absent while unknown. | `src/frontend/lib/domain/factory.ts:254` |
| [`formatKnown`](#interface-formatKnown) | function | ×1 | ×1 | `format(value)`, or `UNKNOWN_MARK` for an unknown value. | `src/frontend/lib/domain/factory.ts:257-259` |
| [`FactoryGatePhase`](#interface-FactoryGatePhase) | type | ×0 | ×0 | What a gate step ran for; `hooks` only from an older factory. | `src/frontend/lib/domain/factory.ts:152` |
| [`FactoryReviewStatus`](#interface-FactoryReviewStatus) | type | ×0 | ×0 | How a review ended; `timeout` only from an older factory. | `src/frontend/lib/domain/factory.ts:154` |
| [`FactorySettings`](#interface-FactorySettings) | type | ×0 | ×0 | The settings a task runs with; each launch's model is recorded on its agent, not here. | `src/frontend/lib/domain/factory.ts:49` |
| [`FactoryStoredSettings`](#interface-FactoryStoredSettings) | type | ×0 | ×0 | What a repo's settings file holds: only the keys set. | `src/frontend/lib/domain/factory.ts:66` |
| [`FactoryTimelineKind`](#interface-FactoryTimelineKind) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:163` |
| [`FactoryTree`](#interface-FactoryTree) | type | ×0 | ×0 | The factory tree, grouped by the factory. | `src/frontend/lib/domain/factory.ts:192` |
| [`FactoryWaveTaskReview`](#interface-FactoryWaveTaskReview) | type | ×0 | ×0 | A review of one task of a wave. | `src/frontend/lib/domain/factory.ts:210` |
| [`UNKNOWN_MARK`](#interface-UNKNOWN_MARK) | constant | ×0 | ×0 | What a view shows for a number the factory does not know: never 0. | `src/frontend/lib/domain/factory.ts:251` |

<a id="interface-formatCost"></a>

**`formatCost`** · `src/frontend/lib/domain/factory.ts:264-266` · function · ×16 files · ×25 uses

```ts
export function formatCost(dollars: MaybeKnown): string
```

`$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two.

<a id="interface-formatDuration"></a>

**`formatDuration`** · `src/frontend/lib/domain/factory.ts:277-284` · function · ×15 files · ×32 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

`42s`, `12m 34s`, `1h 5m`.

<a id="interface-FactoryTask"></a>

**`FactoryTask`** · `src/frontend/lib/domain/factory.ts:116` · type · ×12 files · ×40 uses

```ts
export type FactoryTask
```

A task as a list shows it: a row of `tasks.list`, all its parser checks. The whole tasks an older factory lists are rows too.
What it lacks (branch, session, last message) is in `FactoryTaskDetail`.

<a id="interface-formatTokens"></a>

**`formatTokens`** · `src/frontend/lib/domain/factory.ts:269-274` · function · ×7 files · ×15 uses

```ts
export function formatTokens(count: MaybeKnown): string
```

`950`, `48.2k`, `3.1M`.

<a id="interface-FactoryBoardWave"></a>

**`FactoryBoardWave`** · `src/frontend/lib/domain/factory.ts:205` · type · ×5 files · ×16 uses

```ts
export type FactoryBoardWave
```

A row of the board's waves, with the fields the row of an older factory lacks.

<a id="interface-FactoryAgentRow"></a>

**`FactoryAgentRow`** · `src/frontend/lib/domain/factory.ts:195` · type · ×4 files · ×6 uses

```ts
export type FactoryAgentRow
```

One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded.

<a id="interface-FactoryTimelineEntry"></a>

**`FactoryTimelineEntry`** · `src/frontend/lib/domain/factory.ts:166-168` · type · ×4 files · ×8 uses

```ts
export type FactoryTimelineEntry
```

One entry of a task's timeline, discriminated on `kind`.

<a id="interface-FactoryUsage"></a>

**`FactoryUsage`** · `src/frontend/lib/domain/factory.ts:110` · type · ×4 files · ×8 uses

```ts
export type FactoryUsage
```

Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens.

<a id="interface-FactoryWaveDetail"></a>

**`FactoryWaveDetail`** · `src/frontend/lib/domain/factory.ts:213-218` · interface · ×4 files · ×6 uses

```ts
export interface FactoryWaveDetail extends Omit<FactoryWave, "tasks">
```

`waves.get` answers `{ wave: FactoryWaveDetail }`.

<a id="interface-FactoryWaveRow"></a>

**`FactoryWaveRow`** · `src/frontend/lib/domain/factory.ts:203` · type · ×4 files · ×9 uses

```ts
export type FactoryWaveRow
```

A wave as one line of a listing, part `waveRows` of `waves.list`.

<a id="interface-TASK_STATE_LABELS"></a>

**`TASK_STATE_LABELS`** · `src/frontend/lib/domain/factory.ts:89-100` · constant · ×4 files · ×5 uses

```ts
export const TASK_STATE_LABELS: Record<FactoryShownState, string>
```

<a id="interface-waveStageLabel"></a>

**`waveStageLabel`** · `src/frontend/lib/domain/factory.ts:245-248` · function · ×4 files · ×4 uses

```ts
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string
```

A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it.

<a id="interface-FactoryPlan"></a>

**`FactoryPlan`** · `src/frontend/lib/domain/factory.ts:221` · type · ×3 files · ×5 uses

```ts
export type FactoryPlan
```

`plans.get {plan: <store>}`.

<a id="interface-FactoryTaskDetail"></a>

**`FactoryTaskDetail`** · `src/frontend/lib/domain/factory.ts:118` · type · ×3 files · ×5 uses

```ts
export type FactoryTaskDetail
```

`tasks.get`: the whole task, also a row of it.

<a id="interface-compactStateLabel"></a>

**`compactStateLabel`** · `src/frontend/lib/domain/factory.ts:105-107` · function · ×3 files · ×4 uses

```ts
export function compactStateLabel(state: string): string
```

A task state's words in lower case for compact views; text that names no task state stays as it is.

<a id="interface-ConfigForm"></a>

**`ConfigForm`** · `src/frontend/lib/domain/factory.ts:77` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md#interface-ConfigForm)

<a id="interface-FactoryPreview"></a>

**`FactoryPreview`** · `src/frontend/lib/domain/factory.ts:147` · type · ×2 files · ×4 uses

```ts
export type FactoryPreview
```

<a id="interface-FactoryPromotion"></a>

**`FactoryPromotion`** · `src/frontend/lib/domain/factory.ts:33` · type · ×2 files · ×2 uses

```ts
export type FactoryPromotion
```

A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`).

<a id="interface-FactoryReleaseStatus"></a>

**`FactoryReleaseStatus`** · `src/frontend/lib/domain/factory.ts:35` · type · ×2 files · ×4 uses

```ts
export type FactoryReleaseStatus
```

`release.status`: the release the factory runs against its master, what runs, the last promotion.

<a id="interface-FactoryRoundTrigger"></a>

**`FactoryRoundTrigger`** · `src/frontend/lib/domain/factory.ts:150` · type · ×2 files · ×2 uses

```ts
export type FactoryRoundTrigger
```

What opened a round; `hooks` only in rounds an older factory stored.

<a id="interface-FactoryTier"></a>

**`FactoryTier`** · `src/frontend/lib/domain/factory.ts:51` · type · ×2 files · ×2 uses

```ts
export type FactoryTier
```

<a id="interface-FactoryTimelineData"></a>

**`FactoryTimelineData`** · `src/frontend/lib/domain/factory.ts:157-161` · type · ×2 files · ×5 uses

```ts
export type FactoryTimelineData
```

`data` of each timeline entry kind, with the values only an older factory stored.

<a id="interface-FactoryWave"></a>

**`FactoryWave`** · `src/frontend/lib/domain/factory.ts:183` · type · ×2 files · ×2 uses

```ts
export type FactoryWave
```

A wave as every client sees it: tasks on one branch, reviewed and merged as a whole.

<a id="interface-FactoryWaveList"></a>

**`FactoryWaveList`** · `src/frontend/lib/domain/factory.ts:201` · type · ×2 files · ×2 uses

```ts
export type FactoryWaveList
```

`waves.list`; `brainstorm` is null outside a factory session.

<a id="interface-FactoryWaveListParts"></a>

**`FactoryWaveListParts`** · `src/frontend/lib/domain/factory.ts:207` · type · ×2 files · ×6 uses

```ts
export type FactoryWaveListParts
```

`waves.list` read with `parts`: only the parts asked for are there.

<a id="interface-FormChange"></a>

**`FormChange`** · `src/frontend/lib/domain/factory.ts:77` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md#interface-FormChange)

<a id="interface-ShownField"></a>

**`ShownField`** · `src/frontend/lib/domain/factory.ts:77` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md#interface-ShownField)

<a id="interface-FACTORY_REPO"></a>

**`FACTORY_REPO`** · `src/frontend/lib/domain/factory.ts:30` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_REPO
```

The factory's own repository: `release.status` and `release.promote` compare and promote its master.

<a id="interface-FACTORY_TIERS"></a>

**`FACTORY_TIERS`** · `src/frontend/lib/domain/factory.ts:55` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_TIERS
```

<a id="interface-FactoryActionName"></a>

**`FactoryActionName`** · `src/frontend/lib/domain/factory.ts:24` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/action-names.ts`](../factory-answers/action-names.ts.md#interface-FactoryActionName)

<a id="interface-FactoryConfig"></a>

**`FactoryConfig`** · `src/frontend/lib/domain/factory.ts:80-82` · interface · ×1 files · ×2 uses

```ts
export interface FactoryConfig
```

`config.get`: whether the repo has a `factory.yaml`.

<a id="interface-FactoryModelList"></a>

**`FactoryModelList`** · `src/frontend/lib/domain/factory.ts:44-46` · interface · ×1 files · ×2 uses

```ts
export interface FactoryModelList
```

`models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use.

<a id="interface-FactoryOrchestrator"></a>

**`FactoryOrchestrator`** · `src/frontend/lib/domain/factory.ts:197` · type · ×1 files · ×1 uses

```ts
export type FactoryOrchestrator
```

A wave's orchestrator; `wave` (its wave's id) is its key.

<a id="interface-FactoryPlanSpecification"></a>

**`FactoryPlanSpecification`** · `src/frontend/lib/domain/factory.ts:223` · type · ×1 files · ×1 uses

```ts
export type FactoryPlanSpecification
```

A specification of a plan with what it cost (dollars) and its waves' tags, oldest first.

<a id="interface-FactoryPlanWave"></a>

**`FactoryPlanWave`** · `src/frontend/lib/domain/factory.ts:225` · type · ×1 files · ×3 uses

```ts
export type FactoryPlanWave
```

A declared wave of a plan; `cost` in dollars.

<a id="interface-FactoryRepoAdd"></a>

**`FactoryRepoAdd`** · `src/frontend/lib/domain/factory.ts:38-41` · interface · ×1 files · ×1 uses

```ts
export interface FactoryRepoAdd
```

`repos.add`: the repo it registered (the primary checkout of the path given) and every registered one.

<a id="interface-FactoryRepoSettings"></a>

**`FactoryRepoSettings`** · `src/frontend/lib/domain/factory.ts:69-74` · interface · ×1 files · ×6 uses

```ts
export interface FactoryRepoSettings
```

`settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`.

<a id="interface-FactoryResolvedSettings"></a>

**`FactoryResolvedSettings`** · `src/frontend/lib/domain/factory.ts:64` · type · ×1 files · ×2 uses

```ts
export type FactoryResolvedSettings
```

A repo's settings over the defaults, with `preview`, which only gigachad reads.

<a id="interface-FactoryRoles"></a>

**`FactoryRoles`** · `src/frontend/lib/domain/factory.ts:61` · type · ×1 files · ×2 uses

```ts
export type FactoryRoles
```

The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default.

<a id="interface-FactoryShownState"></a>

**`FactoryShownState`** · `src/frontend/lib/domain/factory.ts:87` · type · ×1 files · ×6 uses

```ts
export type FactoryShownState
```

A task's state as shown: one of the factory's, or `starting` (none yet), `interrupted` or `unknown`.

<a id="interface-FactoryTaskAction"></a>

**`FactoryTaskAction`** · `src/frontend/lib/domain/factory.ts:27` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskAction
```

The task actions the core would accept for a task now, as `FactoryTask.actions` lists them.

<a id="interface-FactoryTaskCommand"></a>

**`FactoryTaskCommand`** · `src/frontend/lib/domain/factory.ts:139` · type · ×1 files · ×3 uses

```ts
export type FactoryTaskCommand
```

Transitions the core takes with the task id alone (`tasks.<command>`).

<a id="interface-FactoryTaskList"></a>

**`FactoryTaskList`** · `src/frontend/lib/domain/factory.ts:121-123` · interface · ×1 files · ×3 uses

```ts
export interface FactoryTaskList
```

`tasks.list`.

<a id="interface-FactoryTaskOverrides"></a>

**`FactoryTaskOverrides`** · `src/frontend/lib/domain/factory.ts:126` · type · ×1 files · ×2 uses

```ts
export type FactoryTaskOverrides
```

Settings over the repo's stored ones for one new task.

<a id="interface-FactoryTaskRemoval"></a>

**`FactoryTaskRemoval`** · `src/frontend/lib/domain/factory.ts:142-145` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTaskRemoval
```

`tasks.remove`: the removed id and, under `force`, what work it dropped.

<a id="interface-FactoryTaskStart"></a>

**`FactoryTaskStart`** · `src/frontend/lib/domain/factory.ts:129-136` · interface · ×1 files · ×3 uses

```ts
export interface FactoryTaskStart
```

The params of `tasks.start`.

<a id="interface-FactoryTaskState"></a>

**`FactoryTaskState`** · `src/frontend/lib/domain/factory.ts:84` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskState
```

<a id="interface-FactoryTierModels"></a>

**`FactoryTierModels`** · `src/frontend/lib/domain/factory.ts:58` · type · ×1 files · ×2 uses

```ts
export type FactoryTierModels
```

The model (`provider/model`) of each tier.

<a id="interface-FactoryTimeline"></a>

**`FactoryTimeline`** · `src/frontend/lib/domain/factory.ts:171-174` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTimeline
```

`tasks.timeline`: the entries after `since`, `next` the cursor for the following read.

<a id="interface-FactoryVersioned"></a>

**`FactoryVersioned`** · `src/frontend/lib/domain/factory.ts:199` · type · ×1 files · ×1 uses

```ts
export type FactoryVersioned<Answer extends { version: number }>
```

An answer as this frontend reads it: without `version` it counts as 1 (contract answer-version), e.g. a copy stored before it.

<a id="interface-FactoryWaveMessage"></a>

**`FactoryWaveMessage`** · `src/frontend/lib/domain/factory.ts:228-231` · interface · ×1 files · ×1 uses

```ts
export interface FactoryWaveMessage
```

`waves.message {id: <wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was open.

<a id="interface-FactoryWaveReview"></a>

**`FactoryWaveReview`** · `src/frontend/lib/domain/factory.ts:181` · type · ×1 files · ×3 uses

```ts
export type FactoryWaveReview
```

One review of a wave's whole diff; its model is `agent.model`.

<a id="interface-FactoryWaveStage"></a>

**`FactoryWaveStage`** · `src/frontend/lib/domain/factory.ts:177` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveStage
```

Where a wave is: a rejected wave is `blocked` with reason `rejected`.

<a id="interface-FactoryWaveTask"></a>

**`FactoryWaveTask`** · `src/frontend/lib/domain/factory.ts:179` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveTask
```

One declared task of a wave and, once started, its task (`taskId`) and state (`pending` before the start).

<a id="interface-MaybeKnown"></a>

**`MaybeKnown`** · `src/frontend/lib/domain/factory.ts:254` · type · ×1 files · ×1 uses

```ts
export type MaybeKnown
```

A cost, time or token count as the factory answers it: null or absent while unknown.

<a id="interface-formatKnown"></a>

**`formatKnown`** · `src/frontend/lib/domain/factory.ts:257-259` · function · ×1 files · ×1 uses

```ts
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string
```

`format(value)`, or `UNKNOWN_MARK` for an unknown value.

<a id="interface-FactoryGatePhase"></a>

**`FactoryGatePhase`** · `src/frontend/lib/domain/factory.ts:152` · type · ×0 files · ×0 uses

```ts
export type FactoryGatePhase
```

What a gate step ran for; `hooks` only from an older factory.

<a id="interface-FactoryReviewStatus"></a>

**`FactoryReviewStatus`** · `src/frontend/lib/domain/factory.ts:154` · type · ×0 files · ×0 uses

```ts
export type FactoryReviewStatus
```

How a review ended; `timeout` only from an older factory.

<a id="interface-FactorySettings"></a>

**`FactorySettings`** · `src/frontend/lib/domain/factory.ts:49` · type · ×0 files · ×0 uses

```ts
export type FactorySettings
```

The settings a task runs with; each launch's model is recorded on its agent, not here.

<a id="interface-FactoryStoredSettings"></a>

**`FactoryStoredSettings`** · `src/frontend/lib/domain/factory.ts:66` · type · ×0 files · ×0 uses

```ts
export type FactoryStoredSettings
```

What a repo's settings file holds: only the keys set.

<a id="interface-FactoryTimelineKind"></a>

**`FactoryTimelineKind`** · `src/frontend/lib/domain/factory.ts:163` · type · ×0 files · ×0 uses

```ts
export type FactoryTimelineKind
```

<a id="interface-FactoryTree"></a>

**`FactoryTree`** · `src/frontend/lib/domain/factory.ts:192` · type · ×0 files · ×0 uses

```ts
export type FactoryTree
```

The factory tree, grouped by the factory.

- `now`: work at it or waiting for a ruling, what needs the supervisor first; empty: the factory is idle
- `plans`: the brainstorm row, then each open plan with its architect, scouts and waves
- `history`: closed rows, newest end first

<a id="interface-FactoryWaveTaskReview"></a>

**`FactoryWaveTaskReview`** · `src/frontend/lib/domain/factory.ts:210` · type · ×0 files · ×0 uses

```ts
export type FactoryWaveTaskReview
```

A review of one task of a wave.

<a id="interface-UNKNOWN_MARK"></a>

**`UNKNOWN_MARK`** · `src/frontend/lib/domain/factory.ts:251` · constant · ×0 files · ×0 uses

```ts
export const UNKNOWN_MARK
```

What a view shows for a number the factory does not know: never 0.
