# `src/frontend/lib/domain/factory.ts`

Types of everything the agent factory answers, plus the shared figure formats and state words of its views

The frontend calls the factory's actions through one route of the backend; this file gives actions, answers and settings the names all factory views use. The formatters and state words live here because the agent tab's code may import only the panel of the factory feature.

Consumes:
- The factory release's published types and action names (committed copies in `lib/factory-answers`)
- The generated API schema for the backend's task preview route

Provides:
- `Factory*` aliases of the published types, with values only an older factory stored added
- The one cost, duration and token format of the factory views; an unknown number shows as `?`
- The words for each task state and the label of a wave's stage

Invariants:
- Shapes the release publishes are aliases, never copies
- Only types are imported from the factory package
- A null or absent cost, time or token count means unknown and is never shown as 0

Facts:
- Shapes written by hand here, such as the wave detail of `waves.get` and the wave message answer, have no type check against the factory
- `FACTORY_REPO` is a fixed absolute path on the owner's machine
- A wave's stage label shows the block reason code but not the wave's `detail` sentence

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/factory-answers/action-names.ts`](../factory-answers/action-names.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPage.tsx`](../../features/factory/AgentPage.tsx.md)
- [`src/frontend/features/factory/AgentPanel.tsx`](../../features/factory/AgentPanel.tsx.md)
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
- [`src/frontend/features/pi/useThreadWork.ts`](../../features/pi/useThreadWork.ts.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](../../features/threads/useSupervisedWork.ts.md)
- [`src/frontend/lib/client/api/factory.ts`](../client/api/factory.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](brainstorm.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](factoryAnswers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formatCost`](#interface-formatCost) | function | ×16 | ×25 | `$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two. | `src/frontend/lib/domain/factory.ts:239-241` |
| [`formatDuration`](#interface-formatDuration) | function | ×15 | ×30 | `42s`, `12m 34s`, `1h 5m`. | `src/frontend/lib/domain/factory.ts:252-259` |
| [`FactoryTask`](#interface-FactoryTask) | type | ×12 | ×40 | A row of `tasks.list`; an older factory lists whole tasks. | `src/frontend/lib/domain/factory.ts:99` |
| [`formatTokens`](#interface-formatTokens) | function | ×7 | ×15 | `950`, `48.2k`, `3.1M`. | `src/frontend/lib/domain/factory.ts:244-249` |
| [`FactoryBoardWave`](#interface-FactoryBoardWave) | type | ×5 | ×16 | A wave row with the fields an older factory's row lacks. | `src/frontend/lib/domain/factory.ts:184` |
| [`FactoryTimelineEntry`](#interface-FactoryTimelineEntry) | type | ×4 | ×10 |  | `src/frontend/lib/domain/factory.ts:144-146` |
| [`FactoryUsage`](#interface-FactoryUsage) | type | ×4 | ×8 | `input` is uncached input tokens; `cost` is dollars rounded to cents. | `src/frontend/lib/domain/factory.ts:96` |
| [`FactoryWaveDetail`](#interface-FactoryWaveDetail) | interface | ×4 | ×6 | `waves.get` answers `{ wave: FactoryWaveDetail }`. | `src/frontend/lib/domain/factory.ts:191-196` |
| [`FactoryWaveRow`](#interface-FactoryWaveRow) | type | ×4 | ×9 | A row of part `waveRows` of `waves.list`. | `src/frontend/lib/domain/factory.ts:182` |
| [`TASK_STATE_LABELS`](#interface-TASK_STATE_LABELS) | constant | ×4 | ×5 |  | `src/frontend/lib/domain/factory.ts:75-86` |
| [`waveStageLabel`](#interface-waveStageLabel) | function | ×4 | ×4 | A wave's stage in words: "interrupted" replaces it, a blocked wave's reason follows it. | `src/frontend/lib/domain/factory.ts:222-225` |
| [`FactoryAgentRow`](#interface-FactoryAgentRow) | type | ×3 | ×6 | A row of the agents table; `agent` is null before a launch is recorded. | `src/frontend/lib/domain/factory.ts:173` |
| [`FactoryTaskDetail`](#interface-FactoryTaskDetail) | type | ×3 | ×5 |  | `src/frontend/lib/domain/factory.ts:100` |
| [`compactStateLabel`](#interface-compactStateLabel) | function | ×3 | ×4 | A task state's words in lower case for compact views; text that names no task state stays as it is. | `src/frontend/lib/domain/factory.ts:91-93` |
| [`ConfigForm`](../factory-answers/answers.ts.md#interface-ConfigForm) | re-export | ×2 | ×5 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:63` |
| [`FactoryPlan`](#interface-FactoryPlan) | type | ×2 | ×3 |  | `src/frontend/lib/domain/factory.ts:198` |
| [`FactoryPreview`](#interface-FactoryPreview) | type | ×2 | ×4 |  | `src/frontend/lib/domain/factory.ts:127` |
| [`FactoryPromotion`](#interface-FactoryPromotion) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:20` |
| [`FactoryReleaseStatus`](#interface-FactoryReleaseStatus) | type | ×2 | ×8 |  | `src/frontend/lib/domain/factory.ts:21` |
| [`FactoryRoundTrigger`](#interface-FactoryRoundTrigger) | type | ×2 | ×2 | What opened a round; `hooks` only in rounds an older factory stored. | `src/frontend/lib/domain/factory.ts:130` |
| [`FactoryScout`](#interface-FactoryScout) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:174` |
| [`FactoryTier`](#interface-FactoryTier) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:37` |
| [`FactoryTimelineData`](#interface-FactoryTimelineData) | type | ×2 | ×5 |  | `src/frontend/lib/domain/factory.ts:136-140` |
| [`FactoryWave`](#interface-FactoryWave) | type | ×2 | ×2 | Tasks on one branch, reviewed and merged as a whole. | `src/frontend/lib/domain/factory.ts:161` |
| [`FactoryWaveList`](#interface-FactoryWaveList) | type | ×2 | ×2 | `waves.list`; `brainstorm` is null outside a factory session. | `src/frontend/lib/domain/factory.ts:180` |
| [`FactoryWaveListParts`](#interface-FactoryWaveListParts) | type | ×2 | ×6 | `waves.list` read with `parts`: only the parts asked for are there. | `src/frontend/lib/domain/factory.ts:186` |
| [`FactoryWaveReview`](#interface-FactoryWaveReview) | type | ×2 | ×4 | A review of a wave's whole diff. | `src/frontend/lib/domain/factory.ts:159` |
| [`FormChange`](../factory-answers/answers.ts.md#interface-FormChange) | re-export | ×2 | ×2 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:63` |
| [`ShownField`](../factory-answers/answers.ts.md#interface-ShownField) | re-export | ×2 | ×7 | from src/frontend/lib/factory-answers/answers.ts | `src/frontend/lib/domain/factory.ts:63` |
| [`FACTORY_REPO`](#interface-FACTORY_REPO) | constant | ×1 | ×2 | The factory's own repository, whose master `release.promote` promotes. | `src/frontend/lib/domain/factory.ts:18` |
| [`FACTORY_TIERS`](#interface-FACTORY_TIERS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:41` |
| [`FactoryActionName`](../factory-answers/action-names.ts.md#interface-FactoryActionName) | re-export | ×1 | ×2 | from src/frontend/lib/factory-answers/action-names.ts | `src/frontend/lib/domain/factory.ts:13` |
| [`FactoryConfig`](#interface-FactoryConfig) | interface | ×1 | ×2 | `config.get`: whether the repo has a `factory.yaml`. | `src/frontend/lib/domain/factory.ts:66-68` |
| [`FactoryModelList`](#interface-FactoryModelList) | interface | ×1 | ×2 | `models.get` and `models.set`: the `provider/model` ids, the only ones a task may use. | `src/frontend/lib/domain/factory.ts:30-32` |
| [`FactoryOrchestrator`](#interface-FactoryOrchestrator) | type | ×1 | ×1 | A wave's orchestrator; `wave`, its wave's id, is its key. | `src/frontend/lib/domain/factory.ts:176` |
| [`FactoryPlanSpecification`](#interface-FactoryPlanSpecification) | type | ×1 | ×1 | `cost` is in dollars, `waves` are tags, oldest first. | `src/frontend/lib/domain/factory.ts:200` |
| [`FactoryPlanWave`](#interface-FactoryPlanWave) | type | ×1 | ×3 | `cost` is in dollars. | `src/frontend/lib/domain/factory.ts:202` |
| [`FactoryRepoAdd`](#interface-FactoryRepoAdd) | interface | ×1 | ×1 | `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. | `src/frontend/lib/domain/factory.ts:24-27` |
| [`FactoryRepoSettings`](#interface-FactoryRepoSettings) | interface | ×1 | ×6 | `settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`. | `src/frontend/lib/domain/factory.ts:55-60` |
| [`FactoryResolvedSettings`](#interface-FactoryResolvedSettings) | type | ×1 | ×2 | A repo's settings over the defaults. | `src/frontend/lib/domain/factory.ts:50` |
| [`FactoryRoles`](#interface-FactoryRoles) | type | ×1 | ×2 | The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. | `src/frontend/lib/domain/factory.ts:47` |
| [`FactoryShownState`](#interface-FactoryShownState) | type | ×1 | ×6 | A task's state as shown: `starting` while the factory has none yet. | `src/frontend/lib/domain/factory.ts:73` |
| [`FactoryTaskAction`](#interface-FactoryTaskAction) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:15` |
| [`FactoryTaskCommand`](#interface-FactoryTaskCommand) | type | ×1 | ×3 | The `tasks.&lt;command>` actions that take the task id alone. | `src/frontend/lib/domain/factory.ts:119` |
| [`FactoryTaskList`](#interface-FactoryTaskList) | interface | ×1 | ×3 |  | `src/frontend/lib/domain/factory.ts:102-104` |
| [`FactoryTaskOverrides`](#interface-FactoryTaskOverrides) | type | ×1 | ×2 | Settings over the repo's for one new task. | `src/frontend/lib/domain/factory.ts:107` |
| [`FactoryTaskRemoval`](#interface-FactoryTaskRemoval) | interface | ×1 | ×1 | `tasks.remove`; `dropped` names the work that `force` discarded. | `src/frontend/lib/domain/factory.ts:122-125` |
| [`FactoryTaskStart`](#interface-FactoryTaskStart) | interface | ×1 | ×3 |  | `src/frontend/lib/domain/factory.ts:109-116` |
| [`FactoryTaskState`](#interface-FactoryTaskState) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:70` |
| [`FactoryTierModels`](#interface-FactoryTierModels) | type | ×1 | ×2 | The model (`provider/model`) of each tier. | `src/frontend/lib/domain/factory.ts:44` |
| [`FactoryTimeline`](#interface-FactoryTimeline) | interface | ×1 | ×1 | `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. | `src/frontend/lib/domain/factory.ts:149-152` |
| [`FactoryVersioned`](#interface-FactoryVersioned) | type | ×1 | ×1 | An answer without `version`, from an older factory or a stored copy, counts as version 1. | `src/frontend/lib/domain/factory.ts:178` |
| [`FactoryWaveMessage`](#interface-FactoryWaveMessage) | interface | ×1 | ×1 | `waves.message`; `question` is the orchestrator's question the message answered, null when none was open. | `src/frontend/lib/domain/factory.ts:205-208` |
| [`FactoryWaveStage`](#interface-FactoryWaveStage) | type | ×1 | ×1 | A rejected wave is `blocked` with reason `rejected`. | `src/frontend/lib/domain/factory.ts:155` |
| [`FactoryWaveTask`](#interface-FactoryWaveTask) | type | ×1 | ×1 | A declared task of a wave; `taskId` is set once it started, its state is `pending` before. | `src/frontend/lib/domain/factory.ts:157` |
| [`MaybeKnown`](#interface-MaybeKnown) | type | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:230` |
| [`formatKnown`](#interface-formatKnown) | function | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:232-234` |
| [`FactoryGatePhase`](#interface-FactoryGatePhase) | type | ×0 | ×0 | `hooks` only from an older factory. | `src/frontend/lib/domain/factory.ts:132` |
| [`FactoryReviewStatus`](#interface-FactoryReviewStatus) | type | ×0 | ×0 | `timeout` only from an older factory. | `src/frontend/lib/domain/factory.ts:134` |
| [`FactorySettings`](#interface-FactorySettings) | type | ×0 | ×0 | The settings a task runs with; the model of a launch is on its agent. | `src/frontend/lib/domain/factory.ts:35` |
| [`FactoryStoredSettings`](#interface-FactoryStoredSettings) | type | ×0 | ×0 | Only the keys a repo's settings file sets. | `src/frontend/lib/domain/factory.ts:52` |
| [`FactoryTimelineKind`](#interface-FactoryTimelineKind) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:142` |
| [`FactoryTree`](#interface-FactoryTree) | type | ×0 | ×0 | The factory tree, grouped by the factory. | `src/frontend/lib/domain/factory.ts:170` |
| [`FactoryWaveTaskReview`](#interface-FactoryWaveTaskReview) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:188` |
| [`UNKNOWN_MARK`](#interface-UNKNOWN_MARK) | constant | ×0 | ×0 | Shown for a number the factory does not know, which it answers as null or absent: never 0. | `src/frontend/lib/domain/factory.ts:228` |

<a id="interface-formatCost"></a>

**`formatCost`** · `src/frontend/lib/domain/factory.ts:239-241` · function · ×16 files · ×25 uses

```ts
export function formatCost(dollars: MaybeKnown): string
```

`$0.0042`, `$0.09`, `$12.50`: four digits below one cent, else two.

<a id="interface-formatDuration"></a>

**`formatDuration`** · `src/frontend/lib/domain/factory.ts:252-259` · function · ×15 files · ×30 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

`42s`, `12m 34s`, `1h 5m`.

<a id="interface-FactoryTask"></a>

**`FactoryTask`** · `src/frontend/lib/domain/factory.ts:99` · type · ×12 files · ×40 uses

```ts
export type FactoryTask
```

A row of `tasks.list`; an older factory lists whole tasks.

<a id="interface-formatTokens"></a>

**`formatTokens`** · `src/frontend/lib/domain/factory.ts:244-249` · function · ×7 files · ×15 uses

```ts
export function formatTokens(count: MaybeKnown): string
```

`950`, `48.2k`, `3.1M`.

<a id="interface-FactoryBoardWave"></a>

**`FactoryBoardWave`** · `src/frontend/lib/domain/factory.ts:184` · type · ×5 files · ×16 uses

```ts
export type FactoryBoardWave
```

A wave row with the fields an older factory's row lacks.

<a id="interface-FactoryTimelineEntry"></a>

**`FactoryTimelineEntry`** · `src/frontend/lib/domain/factory.ts:144-146` · type · ×4 files · ×10 uses

```ts
export type FactoryTimelineEntry
```

<a id="interface-FactoryUsage"></a>

**`FactoryUsage`** · `src/frontend/lib/domain/factory.ts:96` · type · ×4 files · ×8 uses

```ts
export type FactoryUsage
```

`input` is uncached input tokens; `cost` is dollars rounded to cents.

<a id="interface-FactoryWaveDetail"></a>

**`FactoryWaveDetail`** · `src/frontend/lib/domain/factory.ts:191-196` · interface · ×4 files · ×6 uses

```ts
export interface FactoryWaveDetail extends Omit<FactoryWave, "tasks">
```

`waves.get` answers `{ wave: FactoryWaveDetail }`.

<a id="interface-FactoryWaveRow"></a>

**`FactoryWaveRow`** · `src/frontend/lib/domain/factory.ts:182` · type · ×4 files · ×9 uses

```ts
export type FactoryWaveRow
```

A row of part `waveRows` of `waves.list`.

<a id="interface-TASK_STATE_LABELS"></a>

**`TASK_STATE_LABELS`** · `src/frontend/lib/domain/factory.ts:75-86` · constant · ×4 files · ×5 uses

```ts
export const TASK_STATE_LABELS: Record<FactoryShownState, string>
```

<a id="interface-waveStageLabel"></a>

**`waveStageLabel`** · `src/frontend/lib/domain/factory.ts:222-225` · function · ×4 files · ×4 uses

```ts
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string
```

A wave's stage in words: "interrupted" replaces it, a blocked wave's reason follows it.

<a id="interface-FactoryAgentRow"></a>

**`FactoryAgentRow`** · `src/frontend/lib/domain/factory.ts:173` · type · ×3 files · ×6 uses

```ts
export type FactoryAgentRow
```

A row of the agents table; `agent` is null before a launch is recorded.

<a id="interface-FactoryTaskDetail"></a>

**`FactoryTaskDetail`** · `src/frontend/lib/domain/factory.ts:100` · type · ×3 files · ×5 uses

```ts
export type FactoryTaskDetail
```

<a id="interface-compactStateLabel"></a>

**`compactStateLabel`** · `src/frontend/lib/domain/factory.ts:91-93` · function · ×3 files · ×4 uses

```ts
export function compactStateLabel(state: string): string
```

A task state's words in lower case for compact views; text that names no task state stays as it is.

<a id="interface-ConfigForm"></a>

**`ConfigForm`** · `src/frontend/lib/domain/factory.ts:63` · re-export · ×2 files · ×5 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md#interface-ConfigForm)

<a id="interface-FactoryPlan"></a>

**`FactoryPlan`** · `src/frontend/lib/domain/factory.ts:198` · type · ×2 files · ×3 uses

```ts
export type FactoryPlan
```

<a id="interface-FactoryPreview"></a>

**`FactoryPreview`** · `src/frontend/lib/domain/factory.ts:127` · type · ×2 files · ×4 uses

```ts
export type FactoryPreview
```

<a id="interface-FactoryPromotion"></a>

**`FactoryPromotion`** · `src/frontend/lib/domain/factory.ts:20` · type · ×2 files · ×2 uses

```ts
export type FactoryPromotion
```

<a id="interface-FactoryReleaseStatus"></a>

**`FactoryReleaseStatus`** · `src/frontend/lib/domain/factory.ts:21` · type · ×2 files · ×8 uses

```ts
export type FactoryReleaseStatus
```

<a id="interface-FactoryRoundTrigger"></a>

**`FactoryRoundTrigger`** · `src/frontend/lib/domain/factory.ts:130` · type · ×2 files · ×2 uses

```ts
export type FactoryRoundTrigger
```

What opened a round; `hooks` only in rounds an older factory stored.

<a id="interface-FactoryScout"></a>

**`FactoryScout`** · `src/frontend/lib/domain/factory.ts:174` · type · ×2 files · ×2 uses

```ts
export type FactoryScout
```

<a id="interface-FactoryTier"></a>

**`FactoryTier`** · `src/frontend/lib/domain/factory.ts:37` · type · ×2 files · ×2 uses

```ts
export type FactoryTier
```

<a id="interface-FactoryTimelineData"></a>

**`FactoryTimelineData`** · `src/frontend/lib/domain/factory.ts:136-140` · type · ×2 files · ×5 uses

```ts
export type FactoryTimelineData
```

<a id="interface-FactoryWave"></a>

**`FactoryWave`** · `src/frontend/lib/domain/factory.ts:161` · type · ×2 files · ×2 uses

```ts
export type FactoryWave
```

Tasks on one branch, reviewed and merged as a whole.

<a id="interface-FactoryWaveList"></a>

**`FactoryWaveList`** · `src/frontend/lib/domain/factory.ts:180` · type · ×2 files · ×2 uses

```ts
export type FactoryWaveList
```

`waves.list`; `brainstorm` is null outside a factory session.

<a id="interface-FactoryWaveListParts"></a>

**`FactoryWaveListParts`** · `src/frontend/lib/domain/factory.ts:186` · type · ×2 files · ×6 uses

```ts
export type FactoryWaveListParts
```

`waves.list` read with `parts`: only the parts asked for are there.

<a id="interface-FactoryWaveReview"></a>

**`FactoryWaveReview`** · `src/frontend/lib/domain/factory.ts:159` · type · ×2 files · ×4 uses

```ts
export type FactoryWaveReview
```

A review of a wave's whole diff.

<a id="interface-FormChange"></a>

**`FormChange`** · `src/frontend/lib/domain/factory.ts:63` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md#interface-FormChange)

<a id="interface-ShownField"></a>

**`ShownField`** · `src/frontend/lib/domain/factory.ts:63` · re-export · ×2 files · ×7 uses

Defined in [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md#interface-ShownField)

<a id="interface-FACTORY_REPO"></a>

**`FACTORY_REPO`** · `src/frontend/lib/domain/factory.ts:18` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_REPO
```

The factory's own repository, whose master `release.promote` promotes.

<a id="interface-FACTORY_TIERS"></a>

**`FACTORY_TIERS`** · `src/frontend/lib/domain/factory.ts:41` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_TIERS
```

<a id="interface-FactoryActionName"></a>

**`FactoryActionName`** · `src/frontend/lib/domain/factory.ts:13` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/factory-answers/action-names.ts`](../factory-answers/action-names.ts.md#interface-FactoryActionName)

<a id="interface-FactoryConfig"></a>

**`FactoryConfig`** · `src/frontend/lib/domain/factory.ts:66-68` · interface · ×1 files · ×2 uses

```ts
export interface FactoryConfig
```

`config.get`: whether the repo has a `factory.yaml`.

<a id="interface-FactoryModelList"></a>

**`FactoryModelList`** · `src/frontend/lib/domain/factory.ts:30-32` · interface · ×1 files · ×2 uses

```ts
export interface FactoryModelList
```

`models.get` and `models.set`: the `provider/model` ids, the only ones a task may use.

<a id="interface-FactoryOrchestrator"></a>

**`FactoryOrchestrator`** · `src/frontend/lib/domain/factory.ts:176` · type · ×1 files · ×1 uses

```ts
export type FactoryOrchestrator
```

A wave's orchestrator; `wave`, its wave's id, is its key.

<a id="interface-FactoryPlanSpecification"></a>

**`FactoryPlanSpecification`** · `src/frontend/lib/domain/factory.ts:200` · type · ×1 files · ×1 uses

```ts
export type FactoryPlanSpecification
```

`cost` is in dollars, `waves` are tags, oldest first.

<a id="interface-FactoryPlanWave"></a>

**`FactoryPlanWave`** · `src/frontend/lib/domain/factory.ts:202` · type · ×1 files · ×3 uses

```ts
export type FactoryPlanWave
```

`cost` is in dollars.

<a id="interface-FactoryRepoAdd"></a>

**`FactoryRepoAdd`** · `src/frontend/lib/domain/factory.ts:24-27` · interface · ×1 files · ×1 uses

```ts
export interface FactoryRepoAdd
```

`repos.add`: the repo it registered (the primary checkout of the path given) and every registered one.

<a id="interface-FactoryRepoSettings"></a>

**`FactoryRepoSettings`** · `src/frontend/lib/domain/factory.ts:55-60` · interface · ×1 files · ×6 uses

```ts
export interface FactoryRepoSettings
```

`settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`.

<a id="interface-FactoryResolvedSettings"></a>

**`FactoryResolvedSettings`** · `src/frontend/lib/domain/factory.ts:50` · type · ×1 files · ×2 uses

```ts
export type FactoryResolvedSettings
```

A repo's settings over the defaults.

<a id="interface-FactoryRoles"></a>

**`FactoryRoles`** · `src/frontend/lib/domain/factory.ts:47` · type · ×1 files · ×2 uses

```ts
export type FactoryRoles
```

The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default.

<a id="interface-FactoryShownState"></a>

**`FactoryShownState`** · `src/frontend/lib/domain/factory.ts:73` · type · ×1 files · ×6 uses

```ts
export type FactoryShownState
```

A task's state as shown: `starting` while the factory has none yet.

<a id="interface-FactoryTaskAction"></a>

**`FactoryTaskAction`** · `src/frontend/lib/domain/factory.ts:15` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskAction
```

<a id="interface-FactoryTaskCommand"></a>

**`FactoryTaskCommand`** · `src/frontend/lib/domain/factory.ts:119` · type · ×1 files · ×3 uses

```ts
export type FactoryTaskCommand
```

The `tasks.<command>` actions that take the task id alone.

<a id="interface-FactoryTaskList"></a>

**`FactoryTaskList`** · `src/frontend/lib/domain/factory.ts:102-104` · interface · ×1 files · ×3 uses

```ts
export interface FactoryTaskList
```

<a id="interface-FactoryTaskOverrides"></a>

**`FactoryTaskOverrides`** · `src/frontend/lib/domain/factory.ts:107` · type · ×1 files · ×2 uses

```ts
export type FactoryTaskOverrides
```

Settings over the repo's for one new task.

<a id="interface-FactoryTaskRemoval"></a>

**`FactoryTaskRemoval`** · `src/frontend/lib/domain/factory.ts:122-125` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTaskRemoval
```

`tasks.remove`; `dropped` names the work that `force` discarded.

<a id="interface-FactoryTaskStart"></a>

**`FactoryTaskStart`** · `src/frontend/lib/domain/factory.ts:109-116` · interface · ×1 files · ×3 uses

```ts
export interface FactoryTaskStart
```

<a id="interface-FactoryTaskState"></a>

**`FactoryTaskState`** · `src/frontend/lib/domain/factory.ts:70` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskState
```

<a id="interface-FactoryTierModels"></a>

**`FactoryTierModels`** · `src/frontend/lib/domain/factory.ts:44` · type · ×1 files · ×2 uses

```ts
export type FactoryTierModels
```

The model (`provider/model`) of each tier.

<a id="interface-FactoryTimeline"></a>

**`FactoryTimeline`** · `src/frontend/lib/domain/factory.ts:149-152` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTimeline
```

`tasks.timeline`: the entries after `since`, `next` the cursor for the following read.

<a id="interface-FactoryVersioned"></a>

**`FactoryVersioned`** · `src/frontend/lib/domain/factory.ts:178` · type · ×1 files · ×1 uses

```ts
export type FactoryVersioned<Answer extends { version: number }>
```

An answer without `version`, from an older factory or a stored copy, counts as version 1.

<a id="interface-FactoryWaveMessage"></a>

**`FactoryWaveMessage`** · `src/frontend/lib/domain/factory.ts:205-208` · interface · ×1 files · ×1 uses

```ts
export interface FactoryWaveMessage
```

`waves.message`; `question` is the orchestrator's question the message answered, null when none was open.

<a id="interface-FactoryWaveStage"></a>

**`FactoryWaveStage`** · `src/frontend/lib/domain/factory.ts:155` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveStage
```

A rejected wave is `blocked` with reason `rejected`.

<a id="interface-FactoryWaveTask"></a>

**`FactoryWaveTask`** · `src/frontend/lib/domain/factory.ts:157` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveTask
```

A declared task of a wave; `taskId` is set once it started, its state is `pending` before.

<a id="interface-MaybeKnown"></a>

**`MaybeKnown`** · `src/frontend/lib/domain/factory.ts:230` · type · ×1 files · ×1 uses

```ts
export type MaybeKnown
```

<a id="interface-formatKnown"></a>

**`formatKnown`** · `src/frontend/lib/domain/factory.ts:232-234` · function · ×1 files · ×1 uses

```ts
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string
```

<a id="interface-FactoryGatePhase"></a>

**`FactoryGatePhase`** · `src/frontend/lib/domain/factory.ts:132` · type · ×0 files · ×0 uses

```ts
export type FactoryGatePhase
```

`hooks` only from an older factory.

<a id="interface-FactoryReviewStatus"></a>

**`FactoryReviewStatus`** · `src/frontend/lib/domain/factory.ts:134` · type · ×0 files · ×0 uses

```ts
export type FactoryReviewStatus
```

`timeout` only from an older factory.

<a id="interface-FactorySettings"></a>

**`FactorySettings`** · `src/frontend/lib/domain/factory.ts:35` · type · ×0 files · ×0 uses

```ts
export type FactorySettings
```

The settings a task runs with; the model of a launch is on its agent.

<a id="interface-FactoryStoredSettings"></a>

**`FactoryStoredSettings`** · `src/frontend/lib/domain/factory.ts:52` · type · ×0 files · ×0 uses

```ts
export type FactoryStoredSettings
```

Only the keys a repo's settings file sets.

<a id="interface-FactoryTimelineKind"></a>

**`FactoryTimelineKind`** · `src/frontend/lib/domain/factory.ts:142` · type · ×0 files · ×0 uses

```ts
export type FactoryTimelineKind
```

<a id="interface-FactoryTree"></a>

**`FactoryTree`** · `src/frontend/lib/domain/factory.ts:170` · type · ×0 files · ×0 uses

```ts
export type FactoryTree
```

The factory tree, grouped by the factory.

- `now`: work at it or waiting for a ruling, what needs the supervisor first; empty: the factory is idle
- `plans`: the brainstorm row, then each open plan with its architect, scouts and waves
- `history`: closed rows, newest end first

<a id="interface-FactoryWaveTaskReview"></a>

**`FactoryWaveTaskReview`** · `src/frontend/lib/domain/factory.ts:188` · type · ×0 files · ×0 uses

```ts
export type FactoryWaveTaskReview
```

<a id="interface-UNKNOWN_MARK"></a>

**`UNKNOWN_MARK`** · `src/frontend/lib/domain/factory.ts:228` · constant · ×0 files · ×0 uses

```ts
export const UNKNOWN_MARK
```

Shown for a number the factory does not know, which it answers as null or absent: never 0.
