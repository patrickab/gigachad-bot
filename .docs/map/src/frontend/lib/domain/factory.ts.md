# `src/frontend/lib/domain/factory.ts`

Types of everything the agent factory answers, plus the shared cost, duration and wave stage texts of its views

The agent factory runs coding agents on tasks, grouped into waves and plans; the frontend calls its actions through one route of the backend. This file names its actions, answers and settings for all factory views. The formatters live here because the agent tab's code must not import the factory feature, yet both must show costs and times alike.

Consumes:
- The factory release's published answer types (committed copy in `lib/factory-answers`) for waves, plans, reviews, agents and their enumerations
- The generated API schema for the backend's own routes: task diff and task preview

Provides:
- The list of action names the frontend's factory call accepts, kept by hand: it lacks some of the core's actions and names two the core does not have (`brainstorm.flush`, `sessions.cost`)
- One wording for unknown numbers: views show `?`
- The label of a wave's stage, with interruption and block reason

Invariants:
- Waves, plans, wave reviews and agents are aliases of the release's types, never copies; settings, review findings and merge results are hand-written although the release publishes types for them
- Only types are imported from the factory package, so the bundle carries nothing of the release
- A null or absent cost, time or token count means unknown and must never be shown as 0
- The coder's last message is typed only on the answer of `tasks.get`: the factory leaves it out of listed tasks

Facts:
- Hand-written shapes (tasks, settings, timeline, release status, wave detail) follow the factory core by hand: no type check catches a drift
- The task type names a `worktree` the core's task view does not hold
- `FACTORY_REPO` is a fixed absolute path on the owner's machine
- A rejected wave has the stage `blocked` with the reason `rejected`
- A client offers exactly the actions a task lists in `actions`; the core decides what is allowed now
- An answer without `version` counts as version 1
- Costs below ten cents show three decimals because a review on a small model costs less than one cent

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/factory-answers/answers.ts`](../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/branchPatch.ts`](../../features/editor/diff/branchPatch.ts.md)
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
- [`src/frontend/features/factory/taskReview.ts`](../../features/factory/taskReview.ts.md)
- [`src/frontend/features/factory/usage.ts`](../../features/factory/usage.ts.md)
- [`src/frontend/features/factory/useFactoryRepos.ts`](../../features/factory/useFactoryRepos.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](../../features/factory/useTaskTimeline.ts.md)
- [`src/frontend/features/factory/waveTree.ts`](../../features/factory/waveTree.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](../../features/mobile/factory/FactoryRows.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../../features/mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../../features/mobile/factory/WaveScreen.tsx.md)
- [`src/frontend/features/pi/FactoryRelease.tsx`](../../features/pi/FactoryRelease.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/brainstormOverview.ts`](../../features/pi/brainstormOverview.ts.md)
- [`src/frontend/features/pi/factoryDetail.ts`](../../features/pi/factoryDetail.ts.md)
- [`src/frontend/features/pi/factoryView.tsx`](../../features/pi/factoryView.tsx.md)
- [`src/frontend/features/pi/fastLaneCards.ts`](../../features/pi/fastLaneCards.ts.md)
- [`src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`](../../features/pi/planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](../../features/pi/planGraph/planGraphModel.ts.md)
- [`src/frontend/features/pi/subagents.ts`](../../features/pi/subagents.ts.md)
- [`src/frontend/features/pi/useFastLaneTasks.ts`](../../features/pi/useFastLaneTasks.ts.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](../../features/pi/useSessionWaves.ts.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../../features/pi/useThreadFactory.tsx.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../../features/pi/useThreadWork.ts.md)
- [`src/frontend/lib/client/api/factory.ts`](../client/api/factory.ts.md)
- [`src/frontend/lib/client/api/threadWorkspace.ts`](../client/api/threadWorkspace.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](../client/state/factoryReads.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](brainstorm.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](factoryAnswers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryTask`](#interface-FactoryTask) | interface | ×14 | ×38 | A task as `tasks.list` answers it (the core's `ListedTask`); `tasks.get` answers a `FactoryTaskDetail`. | `src/frontend/lib/domain/factory.ts:145-182` |
| [`FactoryWave`](#interface-FactoryWave) | type | ×7 | ×13 | A wave as every client sees it: tasks on one branch, reviewed and merged as a whole. | `src/frontend/lib/domain/factory.ts:313` |
| [`formatCost`](#interface-formatCost) | function | ×7 | ×8 | Dollars, to the tenth of a cent below ten cents: a review on a small model costs less than one cent. | `src/frontend/lib/domain/factory.ts:392-394` |
| [`FactoryAgentRow`](#interface-FactoryAgentRow) | type | ×4 | ×6 | One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded. | `src/frontend/lib/domain/factory.ts:325` |
| [`FactoryTimelineEntry`](#interface-FactoryTimelineEntry) | type | ×4 | ×11 | One entry of a task's timeline (the core's `TimelineEntry`), discriminated on `kind`. | `src/frontend/lib/domain/factory.ts:296-298` |
| [`FactoryUsage`](#interface-FactoryUsage) | type | ×4 | ×8 | Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens. | `src/frontend/lib/domain/factory.ts:139` |
| [`waveStageLabel`](#interface-waveStageLabel) | function | ×4 | ×4 | A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it. | `src/frontend/lib/domain/factory.ts:373-376` |
| [`FactoryListedTask`](#interface-FactoryListedTask) | type | ×3 | ×11 | The part of a `tasks.list` task the Plans tab reads (parsed by `parseFactoryAnswer("tasks.list")`). | `src/frontend/lib/domain/factory.ts:191-200` |
| [`FactoryPlan`](#interface-FactoryPlan) | type | ×3 | ×5 | `plans.get {plan: &lt;store>}`. | `src/frontend/lib/domain/factory.ts:349` |
| [`FactoryReleaseStatus`](#interface-FactoryReleaseStatus) | interface | ×3 | ×5 | `release.status`: the release the factory runs against its master, what runs, the last promotion. | `src/frontend/lib/domain/factory.ts:61-75` |
| [`FactoryTaskDiff`](#interface-FactoryTaskDiff) | type | ×3 | ×4 | The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against where it… | `src/frontend/lib/domain/factory.ts:224` |
| [`FactoryWaveListParts`](#interface-FactoryWaveListParts) | type | ×3 | ×7 | `waves.list` read with `parts`: only the parts asked for are there. | `src/frontend/lib/domain/factory.ts:335` |
| [`FactoryPreview`](#interface-FactoryPreview) | type | ×2 | ×4 |  | `src/frontend/lib/domain/factory.ts:232` |
| [`FactoryPromotion`](#interface-FactoryPromotion) | interface | ×2 | ×2 | A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`). | `src/frontend/lib/domain/factory.ts:46-58` |
| [`FactoryRoundTrigger`](#interface-FactoryRoundTrigger) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:234` |
| [`FactoryTier`](#interface-FactoryTier) | type | ×2 | ×2 |  | `src/frontend/lib/domain/factory.ts:93` |
| [`FactoryTimelineData`](#interface-FactoryTimelineData) | interface | ×2 | ×5 | `data` of each timeline entry kind: the `factory-*` entry's data unchanged, the coder's and the user's text. | `src/frontend/lib/domain/factory.ts:256-291` |
| [`FactoryWaveDetail`](#interface-FactoryWaveDetail) | interface | ×2 | ×2 | `waves.get` answers `{ wave: FactoryWaveDetail }`. | `src/frontend/lib/domain/factory.ts:341-346` |
| [`FactoryWaveList`](#interface-FactoryWaveList) | type | ×2 | ×2 | `waves.list`; `brainstorm` is null outside a factory session. | `src/frontend/lib/domain/factory.ts:331` |
| [`FactoryWaveReview`](#interface-FactoryWaveReview) | type | ×2 | ×5 | One review of a wave's whole diff; its model is `agent.model`. | `src/frontend/lib/domain/factory.ts:311` |
| [`FactoryWaveRow`](#interface-FactoryWaveRow) | type | ×2 | ×4 | A wave as one line of a listing, part `waveRows` of `waves.list`. | `src/frontend/lib/domain/factory.ts:333` |
| [`MaybeKnown`](#interface-MaybeKnown) | type | ×2 | ×4 | A cost, time or token count as the factory answers it: null or absent while unknown. | `src/frontend/lib/domain/factory.ts:382` |
| [`formatKnown`](#interface-formatKnown) | function | ×2 | ×4 | `format(value)`, or `UNKNOWN_MARK` for an unknown value. | `src/frontend/lib/domain/factory.ts:385-387` |
| [`FACTORY_REPO`](#interface-FACTORY_REPO) | constant | ×1 | ×2 | The factory's own repository: `release.status` and `release.promote` compare and promote its master. | `src/frontend/lib/domain/factory.ts:43` |
| [`FACTORY_TIERS`](#interface-FACTORY_TIERS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/factory.ts:97` |
| [`FactoryActionName`](#interface-FactoryActionName) | type | ×1 | ×1 | Every action of the core, called as `callFactory(action, params)`. | `src/frontend/lib/domain/factory.ts:22-37` |
| [`FactoryConfig`](#interface-FactoryConfig) | interface | ×1 | ×2 | `config.get`: the repo's `factory.yaml`, or a draft of one with the files it was drawn from. | `src/frontend/lib/domain/factory.ts:129-134` |
| [`FactoryModelList`](#interface-FactoryModelList) | interface | ×1 | ×2 | `models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use. | `src/frontend/lib/domain/factory.ts:84-86` |
| [`FactoryOrchestrator`](#interface-FactoryOrchestrator) | type | ×1 | ×1 | A wave's orchestrator; `wave` (its wave's id) is its key. | `src/frontend/lib/domain/factory.ts:327` |
| [`FactoryPlanSpecification`](#interface-FactoryPlanSpecification) | type | ×1 | ×1 | A specification of a plan with what it cost (dollars) and its waves' tags, oldest first. | `src/frontend/lib/domain/factory.ts:351` |
| [`FactoryPlanWave`](#interface-FactoryPlanWave) | type | ×1 | ×3 | A declared wave of a plan; `cost` in dollars. | `src/frontend/lib/domain/factory.ts:353` |
| [`FactoryRepoAdd`](#interface-FactoryRepoAdd) | interface | ×1 | ×1 | `repos.add`: the repo it registered (the primary checkout of the path given) and every registered one. | `src/frontend/lib/domain/factory.ts:78-81` |
| [`FactoryRepoSettings`](#interface-FactoryRepoSettings) | interface | ×1 | ×6 | `settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`. | `src/frontend/lib/domain/factory.ts:121-126` |
| [`FactoryResolvedSettings`](#interface-FactoryResolvedSettings) | interface | ×1 | ×2 | A repo's settings over the defaults, with `preview`, which only gigachad reads (the core's `ResolvedSettings`). | `src/frontend/lib/domain/factory.ts:106-110` |
| [`FactoryRoles`](#interface-FactoryRoles) | type | ×1 | ×2 | The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default. | `src/frontend/lib/domain/factory.ts:103` |
| [`FactoryTaskAction`](#interface-FactoryTaskAction) | type | ×1 | ×1 | The task actions the core would accept for a task now, as `FactoryTask.actions` lists them. | `src/frontend/lib/domain/factory.ts:40` |
| [`FactoryTaskCommand`](#interface-FactoryTaskCommand) | type | ×1 | ×3 | Transitions the core takes with the task id alone (`tasks.&lt;command>`). | `src/frontend/lib/domain/factory.ts:221` |
| [`FactoryTaskDetail`](#interface-FactoryTaskDetail) | interface | ×1 | ×1 | `tasks.get`: the task with what a listed one lacks. | `src/frontend/lib/domain/factory.ts:185-188` |
| [`FactoryTaskList`](#interface-FactoryTaskList) | interface | ×1 | ×3 | `tasks.list`. | `src/frontend/lib/domain/factory.ts:203-205` |
| [`FactoryTaskOverrides`](#interface-FactoryTaskOverrides) | type | ×1 | ×2 | Settings over the repo's stored ones for one new task. | `src/frontend/lib/domain/factory.ts:208` |
| [`FactoryTaskRemoval`](#interface-FactoryTaskRemoval) | interface | ×1 | ×1 | `tasks.remove`: the removed id and, under `force`, what work it dropped. | `src/frontend/lib/domain/factory.ts:227-230` |
| [`FactoryTaskStart`](#interface-FactoryTaskStart) | interface | ×1 | ×3 | The params of `tasks.start`. | `src/frontend/lib/domain/factory.ts:211-218` |
| [`FactoryTaskState`](#interface-FactoryTaskState) | type | ×1 | ×2 |  | `src/frontend/lib/domain/factory.ts:136` |
| [`FactoryTierModels`](#interface-FactoryTierModels) | type | ×1 | ×2 | The model (`provider/model`) of each tier. | `src/frontend/lib/domain/factory.ts:100` |
| [`FactoryTimeline`](#interface-FactoryTimeline) | interface | ×1 | ×1 | `tasks.timeline`: the entries after `since`, `next` the cursor for the following read. | `src/frontend/lib/domain/factory.ts:301-304` |
| [`FactoryVersioned`](#interface-FactoryVersioned) | type | ×1 | ×1 | An answer as this frontend reads it: without `version` it counts as 1 (contract answer-version), e.g. a copy stored… | `src/frontend/lib/domain/factory.ts:329` |
| [`FactoryWaveMessage`](#interface-FactoryWaveMessage) | interface | ×1 | ×1 | `waves.message {id: &lt;wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was… | `src/frontend/lib/domain/factory.ts:356-359` |
| [`FactoryWaveStage`](#interface-FactoryWaveStage) | type | ×1 | ×1 | Where a wave is: a rejected wave is `blocked` with reason `rejected`. | `src/frontend/lib/domain/factory.ts:307` |
| [`FactoryWaveTask`](#interface-FactoryWaveTask) | type | ×1 | ×1 | One declared task of a wave and, once started, its task (`taskId`) and state (`pending` before the start). | `src/frontend/lib/domain/factory.ts:309` |
| [`FactoryAgentLaunch`](#interface-FactoryAgentLaunch) | type | ×0 | ×0 | An agent's recorded launch: the tier picked, the model it resolved to, the thinking level. | `src/frontend/lib/domain/factory.ts:142` |
| [`FactoryGatePhase`](#interface-FactoryGatePhase) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:236` |
| [`FactoryReviewFinding`](#interface-FactoryReviewFinding) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:240-245` |
| [`FactoryReviewStatus`](#interface-FactoryReviewStatus) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:238` |
| [`FactoryReviewUsage`](#interface-FactoryReviewUsage) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:247-253` |
| [`FactorySettings`](#interface-FactorySettings) | interface | ×0 | ×0 | The settings a task runs with (the core's `Settings`); each launch's model is recorded on its agent, not here. | `src/frontend/lib/domain/factory.ts:89-91` |
| [`FactoryStoredSettings`](#interface-FactoryStoredSettings) | type | ×0 | ×0 | What a repo's settings file holds: only the keys set (the core's `StoredSettings`). | `src/frontend/lib/domain/factory.ts:113-118` |
| [`FactoryTimelineKind`](#interface-FactoryTimelineKind) | type | ×0 | ×0 |  | `src/frontend/lib/domain/factory.ts:293` |
| [`FactoryTree`](#interface-FactoryTree) | type | ×0 | ×0 | The factory tree, grouped by the factory. | `src/frontend/lib/domain/factory.ts:322` |
| [`FactoryWaveTaskReview`](#interface-FactoryWaveTaskReview) | type | ×0 | ×0 | A review of one task of a wave. | `src/frontend/lib/domain/factory.ts:338` |
| [`UNKNOWN_MARK`](#interface-UNKNOWN_MARK) | constant | ×0 | ×0 | What a view shows for a number the factory does not know: never 0. | `src/frontend/lib/domain/factory.ts:379` |
| [`formatDuration`](#interface-formatDuration) | function | ×0 | ×0 | `42s`, `2m57s`, `1h05m`; whole seconds floored, negative as `0s`. | `src/frontend/lib/domain/factory.ts:397-408` |

<a id="interface-FactoryTask"></a>

**`FactoryTask`** · `src/frontend/lib/domain/factory.ts:145-182` · interface · ×14 files · ×38 uses

```ts
export interface FactoryTask
```

A task as `tasks.list` answers it (the core's `ListedTask`); `tasks.get` answers a `FactoryTaskDetail`.

<a id="interface-FactoryWave"></a>

**`FactoryWave`** · `src/frontend/lib/domain/factory.ts:313` · type · ×7 files · ×13 uses

```ts
export type FactoryWave
```

A wave as every client sees it: tasks on one branch, reviewed and merged as a whole.

<a id="interface-formatCost"></a>

**`formatCost`** · `src/frontend/lib/domain/factory.ts:392-394` · function · ×7 files · ×8 uses

```ts
export function formatCost(dollars: MaybeKnown): string
```

Dollars, to the tenth of a cent below ten cents: a review on a small model costs less than one cent.

<a id="interface-FactoryAgentRow"></a>

**`FactoryAgentRow`** · `src/frontend/lib/domain/factory.ts:325` · type · ×4 files · ×6 uses

```ts
export type FactoryAgentRow
```

One agent of the agents table; its tier is its launch's (`agent`), null before one is recorded.

<a id="interface-FactoryTimelineEntry"></a>

**`FactoryTimelineEntry`** · `src/frontend/lib/domain/factory.ts:296-298` · type · ×4 files · ×11 uses

```ts
export type FactoryTimelineEntry
```

One entry of a task's timeline (the core's `TimelineEntry`), discriminated on `kind`.

<a id="interface-FactoryUsage"></a>

**`FactoryUsage`** · `src/frontend/lib/domain/factory.ts:139` · type · ×4 files · ×8 uses

```ts
export type FactoryUsage
```

Tokens and dollars (rounded to cents) of model calls; `input` is uncached input tokens.

<a id="interface-waveStageLabel"></a>

**`waveStageLabel`** · `src/frontend/lib/domain/factory.ts:373-376` · function · ×4 files · ×4 uses

```ts
export function waveStageLabel(wave: Pick<FactoryWave, "stage" | "reason" | "interrupted">): string
```

A wave's stage as the board and a Pi tab show it: interrupted over the stage, a blocked wave's reason after it.

<a id="interface-FactoryListedTask"></a>

**`FactoryListedTask`** · `src/frontend/lib/domain/factory.ts:191-200` · type · ×3 files · ×11 uses

```ts
export type FactoryListedTask
```

The part of a `tasks.list` task the Plans tab reads (parsed by `parseFactoryAnswer("tasks.list")`).

<a id="interface-FactoryPlan"></a>

**`FactoryPlan`** · `src/frontend/lib/domain/factory.ts:349` · type · ×3 files · ×5 uses

```ts
export type FactoryPlan
```

`plans.get {plan: <store>}`.

<a id="interface-FactoryReleaseStatus"></a>

**`FactoryReleaseStatus`** · `src/frontend/lib/domain/factory.ts:61-75` · interface · ×3 files · ×5 uses

```ts
export interface FactoryReleaseStatus
```

`release.status`: the release the factory runs against its master, what runs, the last promotion.

<a id="interface-FactoryTaskDiff"></a>

**`FactoryTaskDiff`** · `src/frontend/lib/domain/factory.ts:224` · type · ×3 files · ×4 uses

```ts
export type FactoryTaskDiff
```

The backend's diff of the task's code (its branch, or its worktree while that still holds the branch) against where it branched off its target.

<a id="interface-FactoryWaveListParts"></a>

**`FactoryWaveListParts`** · `src/frontend/lib/domain/factory.ts:335` · type · ×3 files · ×7 uses

```ts
export type FactoryWaveListParts
```

`waves.list` read with `parts`: only the parts asked for are there.

<a id="interface-FactoryPreview"></a>

**`FactoryPreview`** · `src/frontend/lib/domain/factory.ts:232` · type · ×2 files · ×4 uses

```ts
export type FactoryPreview
```

<a id="interface-FactoryPromotion"></a>

**`FactoryPromotion`** · `src/frontend/lib/domain/factory.ts:46-58` · interface · ×2 files · ×2 uses

```ts
export interface FactoryPromotion
```

A promotion of the factory's release to its master's head (`release.promote`, `ReleaseStatus.lastPromotion`).

<a id="interface-FactoryRoundTrigger"></a>

**`FactoryRoundTrigger`** · `src/frontend/lib/domain/factory.ts:234` · type · ×2 files · ×2 uses

```ts
export type FactoryRoundTrigger
```

<a id="interface-FactoryTier"></a>

**`FactoryTier`** · `src/frontend/lib/domain/factory.ts:93` · type · ×2 files · ×2 uses

```ts
export type FactoryTier
```

<a id="interface-FactoryTimelineData"></a>

**`FactoryTimelineData`** · `src/frontend/lib/domain/factory.ts:256-291` · interface · ×2 files · ×5 uses

```ts
export interface FactoryTimelineData
```

`data` of each timeline entry kind: the `factory-*` entry's data unchanged, the coder's and the user's text.

<a id="interface-FactoryWaveDetail"></a>

**`FactoryWaveDetail`** · `src/frontend/lib/domain/factory.ts:341-346` · interface · ×2 files · ×2 uses

```ts
export interface FactoryWaveDetail extends Omit<FactoryWave, "tasks">
```

`waves.get` answers `{ wave: FactoryWaveDetail }`.

<a id="interface-FactoryWaveList"></a>

**`FactoryWaveList`** · `src/frontend/lib/domain/factory.ts:331` · type · ×2 files · ×2 uses

```ts
export type FactoryWaveList
```

`waves.list`; `brainstorm` is null outside a factory session.

<a id="interface-FactoryWaveReview"></a>

**`FactoryWaveReview`** · `src/frontend/lib/domain/factory.ts:311` · type · ×2 files · ×5 uses

```ts
export type FactoryWaveReview
```

One review of a wave's whole diff; its model is `agent.model`.

<a id="interface-FactoryWaveRow"></a>

**`FactoryWaveRow`** · `src/frontend/lib/domain/factory.ts:333` · type · ×2 files · ×4 uses

```ts
export type FactoryWaveRow
```

A wave as one line of a listing, part `waveRows` of `waves.list`.

<a id="interface-MaybeKnown"></a>

**`MaybeKnown`** · `src/frontend/lib/domain/factory.ts:382` · type · ×2 files · ×4 uses

```ts
export type MaybeKnown
```

A cost, time or token count as the factory answers it: null or absent while unknown.

<a id="interface-formatKnown"></a>

**`formatKnown`** · `src/frontend/lib/domain/factory.ts:385-387` · function · ×2 files · ×4 uses

```ts
export function formatKnown(value: MaybeKnown, format: (known: number) => string): string
```

`format(value)`, or `UNKNOWN_MARK` for an unknown value.

<a id="interface-FACTORY_REPO"></a>

**`FACTORY_REPO`** · `src/frontend/lib/domain/factory.ts:43` · constant · ×1 files · ×2 uses

```ts
export const FACTORY_REPO
```

The factory's own repository: `release.status` and `release.promote` compare and promote its master.

<a id="interface-FACTORY_TIERS"></a>

**`FACTORY_TIERS`** · `src/frontend/lib/domain/factory.ts:97` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_TIERS
```

<a id="interface-FactoryActionName"></a>

**`FactoryActionName`** · `src/frontend/lib/domain/factory.ts:22-37` · type · ×1 files · ×1 uses

```ts
export type FactoryActionName
```

Every action of the core, called as `callFactory(action, params)`.

<a id="interface-FactoryConfig"></a>

**`FactoryConfig`** · `src/frontend/lib/domain/factory.ts:129-134` · interface · ×1 files · ×2 uses

```ts
export interface FactoryConfig
```

`config.get`: the repo's `factory.yaml`, or a draft of one with the files it was drawn from.

<a id="interface-FactoryModelList"></a>

**`FactoryModelList`** · `src/frontend/lib/domain/factory.ts:84-86` · interface · ×1 files · ×2 uses

```ts
export interface FactoryModelList
```

`models.get` and `models.set`: the user's factory models (`provider/model` ids), the only ones a task may use.

<a id="interface-FactoryOrchestrator"></a>

**`FactoryOrchestrator`** · `src/frontend/lib/domain/factory.ts:327` · type · ×1 files · ×1 uses

```ts
export type FactoryOrchestrator
```

A wave's orchestrator; `wave` (its wave's id) is its key.

<a id="interface-FactoryPlanSpecification"></a>

**`FactoryPlanSpecification`** · `src/frontend/lib/domain/factory.ts:351` · type · ×1 files · ×1 uses

```ts
export type FactoryPlanSpecification
```

A specification of a plan with what it cost (dollars) and its waves' tags, oldest first.

<a id="interface-FactoryPlanWave"></a>

**`FactoryPlanWave`** · `src/frontend/lib/domain/factory.ts:353` · type · ×1 files · ×3 uses

```ts
export type FactoryPlanWave
```

A declared wave of a plan; `cost` in dollars.

<a id="interface-FactoryRepoAdd"></a>

**`FactoryRepoAdd`** · `src/frontend/lib/domain/factory.ts:78-81` · interface · ×1 files · ×1 uses

```ts
export interface FactoryRepoAdd
```

`repos.add`: the repo it registered (the primary checkout of the path given) and every registered one.

<a id="interface-FactoryRepoSettings"></a>

**`FactoryRepoSettings`** · `src/frontend/lib/domain/factory.ts:121-126` · interface · ×1 files · ×6 uses

```ts
export interface FactoryRepoSettings
```

`settings.get`; `source` is the commit the settings are read from, null when the default branch has no `factory.yaml`.

<a id="interface-FactoryResolvedSettings"></a>

**`FactoryResolvedSettings`** · `src/frontend/lib/domain/factory.ts:106-110` · interface · ×1 files · ×2 uses

```ts
export interface FactoryResolvedSettings extends Pick<FactorySettings, "maxRounds">
```

A repo's settings over the defaults, with `preview`, which only gigachad reads (the core's `ResolvedSettings`).

<a id="interface-FactoryRoles"></a>

**`FactoryRoles`** · `src/frontend/lib/domain/factory.ts:103` · type · ×1 files · ×2 uses

```ts
export type FactoryRoles
```

The tier each role runs on; `coder`: the tiers a task's model may name, the last one its default.

<a id="interface-FactoryTaskAction"></a>

**`FactoryTaskAction`** · `src/frontend/lib/domain/factory.ts:40` · type · ×1 files · ×1 uses

```ts
export type FactoryTaskAction
```

The task actions the core would accept for a task now, as `FactoryTask.actions` lists them.

<a id="interface-FactoryTaskCommand"></a>

**`FactoryTaskCommand`** · `src/frontend/lib/domain/factory.ts:221` · type · ×1 files · ×3 uses

```ts
export type FactoryTaskCommand
```

Transitions the core takes with the task id alone (`tasks.<command>`).

<a id="interface-FactoryTaskDetail"></a>

**`FactoryTaskDetail`** · `src/frontend/lib/domain/factory.ts:185-188` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTaskDetail extends FactoryTask
```

`tasks.get`: the task with what a listed one lacks.

<a id="interface-FactoryTaskList"></a>

**`FactoryTaskList`** · `src/frontend/lib/domain/factory.ts:203-205` · interface · ×1 files · ×3 uses

```ts
export interface FactoryTaskList
```

`tasks.list`.

<a id="interface-FactoryTaskOverrides"></a>

**`FactoryTaskOverrides`** · `src/frontend/lib/domain/factory.ts:208` · type · ×1 files · ×2 uses

```ts
export type FactoryTaskOverrides
```

Settings over the repo's stored ones for one new task.

<a id="interface-FactoryTaskRemoval"></a>

**`FactoryTaskRemoval`** · `src/frontend/lib/domain/factory.ts:227-230` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTaskRemoval
```

`tasks.remove`: the removed id and, under `force`, what work it dropped.

<a id="interface-FactoryTaskStart"></a>

**`FactoryTaskStart`** · `src/frontend/lib/domain/factory.ts:211-218` · interface · ×1 files · ×3 uses

```ts
export interface FactoryTaskStart
```

The params of `tasks.start`.

<a id="interface-FactoryTaskState"></a>

**`FactoryTaskState`** · `src/frontend/lib/domain/factory.ts:136` · type · ×1 files · ×2 uses

```ts
export type FactoryTaskState
```

<a id="interface-FactoryTierModels"></a>

**`FactoryTierModels`** · `src/frontend/lib/domain/factory.ts:100` · type · ×1 files · ×2 uses

```ts
export type FactoryTierModels
```

The model (`provider/model`) of each tier.

<a id="interface-FactoryTimeline"></a>

**`FactoryTimeline`** · `src/frontend/lib/domain/factory.ts:301-304` · interface · ×1 files · ×1 uses

```ts
export interface FactoryTimeline
```

`tasks.timeline`: the entries after `since`, `next` the cursor for the following read.

<a id="interface-FactoryVersioned"></a>

**`FactoryVersioned`** · `src/frontend/lib/domain/factory.ts:329` · type · ×1 files · ×1 uses

```ts
export type FactoryVersioned<Answer extends { version: number }>
```

An answer as this frontend reads it: without `version` it counts as 1 (contract answer-version), e.g. a copy stored before it.

<a id="interface-FactoryWaveMessage"></a>

**`FactoryWaveMessage`** · `src/frontend/lib/domain/factory.ts:356-359` · interface · ×1 files · ×1 uses

```ts
export interface FactoryWaveMessage
```

`waves.message {id: <wave id>, text}`: `question` is the orchestrator's open question it answers, null when none was open.

<a id="interface-FactoryWaveStage"></a>

**`FactoryWaveStage`** · `src/frontend/lib/domain/factory.ts:307` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveStage
```

Where a wave is: a rejected wave is `blocked` with reason `rejected`.

<a id="interface-FactoryWaveTask"></a>

**`FactoryWaveTask`** · `src/frontend/lib/domain/factory.ts:309` · type · ×1 files · ×1 uses

```ts
export type FactoryWaveTask
```

One declared task of a wave and, once started, its task (`taskId`) and state (`pending` before the start).

<a id="interface-FactoryAgentLaunch"></a>

**`FactoryAgentLaunch`** · `src/frontend/lib/domain/factory.ts:142` · type · ×0 files · ×0 uses

```ts
export type FactoryAgentLaunch
```

An agent's recorded launch: the tier picked, the model it resolved to, the thinking level.

<a id="interface-FactoryGatePhase"></a>

**`FactoryGatePhase`** · `src/frontend/lib/domain/factory.ts:236` · type · ×0 files · ×0 uses

```ts
export type FactoryGatePhase
```

<a id="interface-FactoryReviewFinding"></a>

**`FactoryReviewFinding`** · `src/frontend/lib/domain/factory.ts:240-245` · interface · ×0 files · ×0 uses

```ts
export interface FactoryReviewFinding
```

<a id="interface-FactoryReviewStatus"></a>

**`FactoryReviewStatus`** · `src/frontend/lib/domain/factory.ts:238` · type · ×0 files · ×0 uses

```ts
export type FactoryReviewStatus
```

<a id="interface-FactoryReviewUsage"></a>

**`FactoryReviewUsage`** · `src/frontend/lib/domain/factory.ts:247-253` · interface · ×0 files · ×0 uses

```ts
export interface FactoryReviewUsage
```

<a id="interface-FactorySettings"></a>

**`FactorySettings`** · `src/frontend/lib/domain/factory.ts:89-91` · interface · ×0 files · ×0 uses

```ts
export interface FactorySettings
```

The settings a task runs with (the core's `Settings`); each launch's model is recorded on its agent, not here.

<a id="interface-FactoryStoredSettings"></a>

**`FactoryStoredSettings`** · `src/frontend/lib/domain/factory.ts:113-118` · type · ×0 files · ×0 uses

```ts
export type FactoryStoredSettings
```

What a repo's settings file holds: only the keys set (the core's `StoredSettings`).

<a id="interface-FactoryTimelineKind"></a>

**`FactoryTimelineKind`** · `src/frontend/lib/domain/factory.ts:293` · type · ×0 files · ×0 uses

```ts
export type FactoryTimelineKind
```

<a id="interface-FactoryTree"></a>

**`FactoryTree`** · `src/frontend/lib/domain/factory.ts:322` · type · ×0 files · ×0 uses

```ts
export type FactoryTree
```

The factory tree, grouped by the factory.

- `now`: work at it or waiting for a ruling, what needs the supervisor first; empty: the factory is idle
- `plans`: the brainstorm row, then each open plan with its architect, scouts and waves
- `history`: closed rows, newest end first

<a id="interface-FactoryWaveTaskReview"></a>

**`FactoryWaveTaskReview`** · `src/frontend/lib/domain/factory.ts:338` · type · ×0 files · ×0 uses

```ts
export type FactoryWaveTaskReview
```

A review of one task of a wave.

<a id="interface-UNKNOWN_MARK"></a>

**`UNKNOWN_MARK`** · `src/frontend/lib/domain/factory.ts:379` · constant · ×0 files · ×0 uses

```ts
export const UNKNOWN_MARK
```

What a view shows for a number the factory does not know: never 0.

<a id="interface-formatDuration"></a>

**`formatDuration`** · `src/frontend/lib/domain/factory.ts:397-408` · function · ×0 files · ×0 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

`42s`, `2m57s`, `1h05m`; whole seconds floored, negative as `0s`.
