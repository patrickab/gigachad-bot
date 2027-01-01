# `packages/agent-factory/src/plan/plan-store.ts`

Creates and reads a plan's store, branch and specifications, and brings the target into the plan's branch on demand.

Each plan has one store per repository, with a central branch and worktree on which its waves build. This file sets them up, answers questions about a plan's specifications, waves and landing, and brings the target into the central branch before a wave starts or is retried. Approval, landing, wave start and retry, and the target sync all build on it.

Consumes:
- The plan record and the specifications in the brainstorm that the plan names
- The branch the creation is given as the plan's target; without one the branch checked out in the repository
- The start's refusals in `plan-startable.ts`, run before the claim: they keep a foreign branch of the plan's name from being taken for a leftover
- The shared fork of central branches (`central-worktree/fork.ts`), which makes the branch and worktree and undoes them when the store or its log cannot be written
- The shared sync of central branches (`central-worktree/sync.ts`), which does the merge

Provides:
- A new plan store named `<repo dir>/<plan name>`, whose branch has the plan's name
- The plan's central branch in the form the shared code of `central-worktree/` takes, derived from the plan's state on each use
- The plan record of a plan store, null when the store is no plan or has no record
- The order in which a plan's stores land, built-on repositories first, by the links of its goals
- The Markdown of a specification that serves as its wave's goal
- The plan-specific steps that declaring, updating and retrying a wave need
- Which specifications merged waves serve, and whether a plan is built: every wave final, one merged, and a merged one for each specification
- The waves a plan's last landing does not cover, and by it whether a plan has landed with no wave declared since; the rule itself lies in `plan-state.ts`
- Whether a landing moved the target without having ended
- Whether a plan's latest landing brought a commit to the target, which then needs no gate proof; a commit the landing only found there does not count
- Which wave was declared for a conflict of the plan's branch with its target, told by its log: that conflict belongs to its first task and it has no goal
- Whether every wave of the plan's own work was cancelled, not counting fix waves for such a conflict, whether open or ended
- The plan steps of declaring and updating a wave, with the lock under which a goal gets a wave; the caller chooses the look at the goals that runs under it
- The instruction by which an agent merges the target into the plan's branch by hand, in a temporary worktree

Invariants:
- A store is created only after the plan record claimed it: creation deletes an existing branch of the plan's name as a leftover
- A leftover branch is refused, never deleted, when it holds commits its target lacks or its worktree holds uncommitted changes that git does not ignore
- The landing lookup reads each plan's state on every call and keeps none of it: a plan can land after its last wave ended

State:
- The central branch and its worktree in the repository; the plan's identity is in the store's plan log

Facts:
- The manual merge instruction sets `GIT_REPLACE_REF_BASE`, else git would conflict on goals that landed in the target's clean history
- The creation does not check the plan name: the reserved names `map` and `brainstorm`, stores of which exist per repository, are refused by the start's checks in `plan-startable.ts`
- A landing covers the waves declared until it read them; one recorded without that time covers those declared until the landing
- A wave gets its declaration time shortly before its record is written: a landing that reads the waves in between counts it as covered
- An unfinished landing may still be running: only its lock tells it from an interrupted one
- The sync before a wave's start or retry takes the target's tip without asking for its proof: the wave's own proof runs on the synced tip
- A store exists as a plan only once its plan log has a declaration
- Any change of the specification Markdown changes, at the next approval, the goal of every specification's wave that still takes one: not reviewing, merging, merged or cancelled
- A cycle among specifications, which only records older than the field `after` can hold, makes the landing order throw
- A sync conflict is an answer and not an error; it refuses the start or blocks the retry of a wave only while no fix wave for such a conflict is open, else that fix wave itself could never be retried
- Uncommitted worktree changes that do not apply on the synced tip fail the sync here; the landing calls the shared sync itself and handles them
- The last ended wave is meaningful only when a wave is final: with open waves alone it still answers one of them
- The landing lookup finds a plan only through a merged wave that names its store, of any age, and counts only a plan of the asked repository
- The check that the plan's own work was cancelled is also true for no waves and ignores whether a fix wave is still open: a caller checks both itself

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`factory/preview_sample_plan.ts`](../../../../factory/preview_sample_plan.ts.md)
- [`packages/agent-factory/src/actions/actions-graph.ts`](../actions/actions-graph.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/calling-agent.ts`](../actions/calling-agent.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](architect-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](link-changes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-notes.ts`](plan-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](report-finding.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](sync-facts.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](work-graph.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lastEndedWave`](#interface-lastEndedWave) | function | ×6 | ×7 | The wave whose final stage came last; undefined for no wave. | `packages/agent-factory/src/plan/plan-store.ts:289-293` |
| [`planRecordOf`](#interface-planRecordOf) | function | ×5 | ×6 | The plan record of `plan` in the brainstorm of `plan.brainstormRepo`. | `packages/agent-factory/src/plan/plan-store.ts:50-56` |
| [`WAVE_PLAN_STEPS`](#interface-WAVE_PLAN_STEPS) | constant | ×4 | ×5 | `wavePlanSteps` for a caller that only needs the goals to belong to the plan. | `packages/agent-factory/src/plan/plan-store.ts:232` |
| [`mergedGoals`](#interface-mergedGoals) | function | ×4 | ×4 | The ids of the specifications merged waves among `waves` serve. | `packages/agent-factory/src/plan/plan-store.ts:275-278` |
| [`planCentral`](#interface-planCentral) | constant | ×4 | ×6 | The plan's central branch as the shared code of `central-worktree/` takes it. | `packages/agent-factory/src/plan/plan-store.ts:159` |
| [`specificationMarkdown`](#interface-specificationMarkdown) | function | ×4 | ×5 | What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,… | `packages/agent-factory/src/plan/plan-store.ts:124-128` |
| [`unfinishedLanding`](#interface-unfinishedLanding) | function | ×4 | ×4 | The landing of `plan` that moved the target but did not end: it runs (`landingLockPath` is held) or was interrupted. | `packages/agent-factory/src/plan/plan-store.ts:309-314` |
| [`wavesOfPlan`](#interface-wavesOfPlan) | function | ×4 | ×4 | The waves of the plan, oldest first. | `packages/agent-factory/src/plan/plan-store.ts:270-272` |
| [`isPlanLanded`](#interface-isPlanLanded) | function | ×3 | ×4 | `isLandedWith` for a caller that has not read the store's waves: it reads every wave record. | `packages/agent-factory/src/plan/plan-store.ts:317-321` |
| [`isPlanSetAside`](#interface-isPlanSetAside) | function | ×3 | ×3 | Whether the store's plan was stopped or its record deleted: nothing of it lands or is synced. | `packages/agent-factory/src/plan/plan-store.ts:42-47` |
| [`landingLockPath`](#interface-landingLockPath) | constant | ×3 | ×4 | The lock a landing of the plan store holds: one at a time, across processes. | `packages/agent-factory/src/plan/plan-store.ts:306` |
| [`planConflictOf`](#interface-planConflictOf) | function | ×3 | ×3 | The conflict of the plan's central branch with its target that the wave was declared to resolve; null for any other… | `packages/agent-factory/src/plan/plan-store.ts:252-255` |
| [`planSpecifications`](#interface-planSpecifications) | function | ×3 | ×3 | The specifications of the plan store `plan` for its own repository, in brainstorm order; `not_found` without a plan… | `packages/agent-factory/src/plan/plan-store.ts:90-96` |
| [`specificationRepo`](#interface-specificationRepo) | function | ×3 | ×3 | The primary checkout of a specification item's repository; its `""` names the brainstorm's own. | `packages/agent-factory/src/plan/plan-store.ts:65-70` |
| [`WAVE_RETRY_STEPS`](#interface-WAVE_RETRY_STEPS) | constant | ×2 | ×3 | The plan steps of retrying a wave, handed to `retryWave` and `retryOnGreenTarget`. | `packages/agent-factory/src/plan/plan-store.ts:267` |
| [`createPlanStore`](#interface-createPlanStore) | function | ×2 | ×2 | The plan store `&lt;basename(repo)>/&lt;planName>` with its central branch `planName` off `target`, by default the branch… | `packages/agent-factory/src/plan/plan-store.ts:142-156` |
| [`isConflictWaveOpen`](#interface-isConflictWaveOpen) | function | ×2 | ×2 |  | `packages/agent-factory/src/plan/plan-store.ts:257-259` |
| [`isLandedWith`](#interface-isLandedWith) | function | ×2 | ×3 | Whether `plan` landed and its landing covers all of `waves`, all of its store (a later one reopens it); false for a… | `packages/agent-factory/src/plan/plan-store.ts:301-303` |
| [`isPlanBuilt`](#interface-isPlanBuilt) | function | ×2 | ×2 | Whether the plan with `waves` in all its stores is built: every wave final, one merged, and a merged one for each of… | `packages/agent-factory/src/plan/plan-store.ts:281-286` |
| [`isPlanWorkCancelled`](#interface-isPlanWorkCancelled) | function | ×2 | ×2 | Whether every wave of the plan's own work among `waves` was cancelled; a fix wave for a conflict with the target is… | `packages/agent-factory/src/plan/plan-store.ts:262-264` |
| [`planNamesByStore`](#interface-planNamesByStore) | function | ×2 | ×2 | The plan name each store in the plan records' `factory_plans` belongs to: that of the first record claiming it. | `packages/agent-factory/src/plan/plan-store.ts:33-39` |
| [`primaryRepo`](#interface-primaryRepo) | function | ×2 | ×4 | The primary checkout of the repository the absolute path `repo` is in. | `packages/agent-factory/src/plan/plan-store.ts:73-75` |
| [`storePlanRecord`](#interface-storePlanRecord) | function | ×2 | ×2 | The plan record of the plan store `store` and its brainstorm; null when the store is no plan or has no record. | `packages/agent-factory/src/plan/plan-store.ts:59-62` |
| [`isPlanLanding`](#interface-isPlanLanding) | function | ×1 | ×1 | Whether the last landing of a plan of `repo`, found through its waves however old, brought `commit` to the target; one… | `packages/agent-factory/src/plan/plan-store.ts:202-209` |
| [`manualTargetMergeText`](#interface-manualTargetMergeText) | function | ×1 | ×2 | How an agent merges the plan's target into its central branch itself: in a temporary worktree, since a landing or sync… | `packages/agent-factory/src/plan/plan-store.ts:182-191` |
| [`newlyCoveredWaves`](#interface-newlyCoveredWaves) | function | ×1 | ×2 | The `waves` of `plan` its last landing does not cover (`lastLandingCovers`). | `packages/agent-factory/src/plan/plan-store.ts:296-298` |
| [`planSpecificationOf`](#interface-planSpecificationOf) | function | ×1 | ×1 | The specification item of `brainstorm` as a `PlanSpecification`. | `packages/agent-factory/src/plan/plan-store.ts:78-81` |
| [`planStoresInLandingOrder`](#interface-planStoresInLandingOrder) | function | ×1 | ×1 | Every store of the plan `state` belongs to, in landing order: by each store's first specification in a topological… | `packages/agent-factory/src/plan/plan-store.ts:107-117` |
| [`planStoresOf`](#interface-planStoresOf) | function | ×1 | ×1 | The plan stores `waves` name. | `packages/agent-factory/src/plan/plan-store.ts:194-196` |
| [`syncConflictText`](#interface-syncConflictText) | function | ×1 | ×1 | Why a sync's conflict stops its caller, and the merge that resolves it. | `packages/agent-factory/src/plan/plan-store.ts:173-175` |
| [`wavePlanSteps`](#interface-wavePlanSteps) | constant | ×1 | ×1 | The plan steps of declaring and updating a wave, handed to `declareWave` and `updateWave`; `requireSpecifications` is… | `packages/agent-factory/src/plan/plan-store.ts:212-229` |
| [`PlanStoreShare`](#interface-PlanStoreShare) | type | ×0 | ×0 | One store of a plan and the ids of the plan's specifications in its repository. | `packages/agent-factory/src/plan/plan-store.ts:99` |
| [`requireSpecifications`](#interface-requireSpecifications) | function | ×0 | ×0 | Throws `invalid` unless every id of `ids` is a specification of `plan`; `action` starts the error's text. | `packages/agent-factory/src/plan/plan-store.ts:131-135` |
| [`syncPlanCentral`](#interface-syncPlanCentral) | function | ×0 | ×0 | Brings `plan.target`'s tip into the central branch (`syncCentral`), proven or not: what works on that tip proves it.… | `packages/agent-factory/src/plan/plan-store.ts:165-170` |

<a id="interface-lastEndedWave"></a>

**`lastEndedWave`** · `packages/agent-factory/src/plan/plan-store.ts:289-293` · function · ×6 files · ×7 uses

```ts
export function lastEndedWave<Wave extends WaveDigest>(waves: Wave[]): Wave | undefined
```

The wave whose final stage came last; undefined for no wave.

<a id="interface-planRecordOf"></a>

**`planRecordOf`** · `packages/agent-factory/src/plan/plan-store.ts:50-56` · function · ×5 files · ×6 uses

```ts
export async function planRecordOf(plan: PlanState): Promise<{ brainstorm: Brainstorm; record: Item }>
```

The plan record of `plan` in the brainstorm of `plan.brainstormRepo`.

<a id="interface-WAVE_PLAN_STEPS"></a>

**`WAVE_PLAN_STEPS`** · `packages/agent-factory/src/plan/plan-store.ts:232` · constant · ×4 files · ×5 uses

```ts
export const WAVE_PLAN_STEPS
```

`wavePlanSteps` for a caller that only needs the goals to belong to the plan.

<a id="interface-mergedGoals"></a>

**`mergedGoals`** · `packages/agent-factory/src/plan/plan-store.ts:275-278` · function · ×4 files · ×4 uses

```ts
export function mergedGoals(waves: readonly Pick<WaveFold, "stage" | "specifications">[]): Set<string>
```

The ids of the specifications merged waves among `waves` serve.

<a id="interface-planCentral"></a>

**`planCentral`** · `packages/agent-factory/src/plan/plan-store.ts:159` · constant · ×4 files · ×6 uses

```ts
export const planCentral
```

The plan's central branch as the shared code of `central-worktree/` takes it.

<a id="interface-specificationMarkdown"></a>

**`specificationMarkdown`** · `packages/agent-factory/src/plan/plan-store.ts:124-128` · function · ×4 files · ×5 uses

```ts
export function specificationMarkdown(specification: PlanSpecification): string
```

What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,
Requirements and Constraints as bullets, each only with entries.
- The approval compares an open wave's goal with this render: any change of it changes every open wave's goal

<a id="interface-unfinishedLanding"></a>

**`unfinishedLanding`** · `packages/agent-factory/src/plan/plan-store.ts:309-314` · function · ×4 files · ×4 uses

```ts
export async function unfinishedLanding({ plan, repo, target }: PlanState): Promise<LandingIntent | null>
```

The landing of `plan` that moved the target but did not end: it runs (`landingLockPath` is held) or was interrupted.

<a id="interface-wavesOfPlan"></a>

**`wavesOfPlan`** · `packages/agent-factory/src/plan/plan-store.ts:270-272` · function · ×4 files · ×4 uses

```ts
export async function wavesOfPlan(plan: PlanState): Promise<WaveFile[]>
```

The waves of the plan, oldest first.

<a id="interface-isPlanLanded"></a>

**`isPlanLanded`** · `packages/agent-factory/src/plan/plan-store.ts:317-321` · function · ×3 files · ×4 uses

```ts
export async function isPlanLanded(store: string): Promise<boolean>
```

`isLandedWith` for a caller that has not read the store's waves: it reads every wave record.

<a id="interface-isPlanSetAside"></a>

**`isPlanSetAside`** · `packages/agent-factory/src/plan/plan-store.ts:42-47` · function · ×3 files · ×3 uses

```ts
export async function isPlanSetAside({ plan, brainstormRepo }: PlanState): Promise<boolean>
```

Whether the store's plan was stopped or its record deleted: nothing of it lands or is synced.

<a id="interface-landingLockPath"></a>

**`landingLockPath`** · `packages/agent-factory/src/plan/plan-store.ts:306` · constant · ×3 files · ×4 uses

```ts
export const landingLockPath
```

The lock a landing of the plan store holds: one at a time, across processes.

<a id="interface-planConflictOf"></a>

**`planConflictOf`** · `packages/agent-factory/src/plan/plan-store.ts:252-255` · function · ×3 files · ×3 uses

```ts
export function planConflictOf({ goal, tasks, conflicts }: WaveDigest["fold"]): Pick<WaveConflict, "key" | "onto" | "from"> | null
```

The conflict of the plan's central branch with its target that the wave was declared to resolve; null for any other wave.
One a wave met itself is of a later task, or of a wave with a goal, whose tasks come after its declaration.

<a id="interface-planSpecifications"></a>

**`planSpecifications`** · `packages/agent-factory/src/plan/plan-store.ts:90-96` · function · ×3 files · ×3 uses

```ts
export async function planSpecifications(plan: string): Promise<PlanSpecification[]>
```

The specifications of the plan store `plan` for its own repository, in brainstorm order; `not_found` without a plan record.

<a id="interface-specificationRepo"></a>

**`specificationRepo`** · `packages/agent-factory/src/plan/plan-store.ts:65-70` · function · ×3 files · ×3 uses

```ts
export async function specificationRepo(brainstorm: Brainstorm, item: Item): Promise<string>
```

The primary checkout of a specification item's repository; its `""` names the brainstorm's own.

<a id="interface-WAVE_RETRY_STEPS"></a>

**`WAVE_RETRY_STEPS`** · `packages/agent-factory/src/plan/plan-store.ts:267` · constant · ×2 files · ×3 uses

```ts
export const WAVE_RETRY_STEPS: RetryPlanSteps
```

The plan steps of retrying a wave, handed to `retryWave` and `retryOnGreenTarget`.

<a id="interface-createPlanStore"></a>

**`createPlanStore`** · `packages/agent-factory/src/plan/plan-store.ts:142-156` · function · ×2 files · ×2 uses

```ts
export async function createPlanStore(repo: string, planName: string, brainstormRepo: string, origin: string | undefined, givenTarget?: string): Promise<PlanState>
```

The plan store `<basename(repo)>/<planName>` with its central branch `planName` off `target`, by default the
branch checked out in `repo`, its worktree and plan log. Replaces what a creation that was cut off left, `refused` when work
lies in it; the caller holds the claim on the store.

<a id="interface-isConflictWaveOpen"></a>

**`isConflictWaveOpen`** · `packages/agent-factory/src/plan/plan-store.ts:257-259` · function · ×2 files · ×2 uses

```ts
export function isConflictWaveOpen(wave: WaveDigest): boolean
```

<a id="interface-isLandedWith"></a>

**`isLandedWith`** · `packages/agent-factory/src/plan/plan-store.ts:301-303` · function · ×2 files · ×3 uses

```ts
export function isLandedWith(plan: PlanState | null, waves: readonly WaveDigest[]): boolean
```

Whether `plan` landed and its landing covers all of `waves`, all of its store (a later one reopens it); false for a store without a plan.

<a id="interface-isPlanBuilt"></a>

**`isPlanBuilt`** · `packages/agent-factory/src/plan/plan-store.ts:281-286` · function · ×2 files · ×2 uses

```ts
export function isPlanBuilt(waves: readonly WaveDigest[], specificationIds: readonly string[]): boolean
```

Whether the plan with `waves` in all its stores is built: every wave final, one merged, and a merged one for each of `specificationIds`.

<a id="interface-isPlanWorkCancelled"></a>

**`isPlanWorkCancelled`** · `packages/agent-factory/src/plan/plan-store.ts:262-264` · function · ×2 files · ×2 uses

```ts
export function isPlanWorkCancelled(waves: readonly WaveDigest[]): boolean
```

Whether every wave of the plan's own work among `waves` was cancelled; a fix wave for a conflict with the target is none of it.

<a id="interface-planNamesByStore"></a>

**`planNamesByStore`** · `packages/agent-factory/src/plan/plan-store.ts:33-39` · function · ×2 files · ×2 uses

```ts
export function planNamesByStore(planRecords: readonly Item[]): Map<string, string>
```

The plan name each store in the plan records' `factory_plans` belongs to: that of the first record claiming it.

<a id="interface-primaryRepo"></a>

**`primaryRepo`** · `packages/agent-factory/src/plan/plan-store.ts:73-75` · function · ×2 files · ×4 uses

```ts
export async function primaryRepo(repo: string): Promise<string>
```

The primary checkout of the repository the absolute path `repo` is in.

<a id="interface-storePlanRecord"></a>

**`storePlanRecord`** · `packages/agent-factory/src/plan/plan-store.ts:59-62` · function · ×2 files · ×2 uses

```ts
export async function storePlanRecord(store: string): Promise<{ brainstorm: Brainstorm; record: Item } | null>
```

The plan record of the plan store `store` and its brainstorm; null when the store is no plan or has no record.

<a id="interface-isPlanLanding"></a>

**`isPlanLanding`** · `packages/agent-factory/src/plan/plan-store.ts:202-209` · function · ×1 files · ×1 uses

```ts
export async function isPlanLanding(repo: string, commit: string): Promise<boolean>
```

Whether the last landing of a plan of `repo`, found through its waves however old, brought `commit` to the target; one
it only found there does not count. The plans are read each time: one can land after its last wave ended.

<a id="interface-manualTargetMergeText"></a>

**`manualTargetMergeText`** · `packages/agent-factory/src/plan/plan-store.ts:182-191` · function · ×1 files · ×2 uses

```ts
export function manualTargetMergeText({ repo, branch, target, worktree }: PlanState): string
```

How an agent merges the plan's target into its central branch itself: in a temporary worktree, since a landing or
sync that runs meanwhile resets the plan's central worktree and loses edits made there. Its merges know the landed
branches as the factory's do, else they would conflict on landed goals.

<a id="interface-newlyCoveredWaves"></a>

**`newlyCoveredWaves`** · `packages/agent-factory/src/plan/plan-store.ts:296-298` · function · ×1 files · ×2 uses

```ts
export function newlyCoveredWaves<Wave extends WaveDigest>(plan: PlanState, waves: readonly Wave[]): Wave[]
```

The `waves` of `plan` its last landing does not cover (`lastLandingCovers`).

<a id="interface-planSpecificationOf"></a>

**`planSpecificationOf`** · `packages/agent-factory/src/plan/plan-store.ts:78-81` · function · ×1 files · ×1 uses

```ts
export async function planSpecificationOf(brainstorm: Brainstorm, item: Item): Promise<PlanSpecification>
```

The specification item of `brainstorm` as a `PlanSpecification`.

<a id="interface-planStoresInLandingOrder"></a>

**`planStoresInLandingOrder`** · `packages/agent-factory/src/plan/plan-store.ts:107-117` · function · ×1 files · ×1 uses

```ts
export async function planStoresInLandingOrder(state: PlanState): Promise<PlanStoreShare[]>
```

Every store of the plan `state` belongs to, in landing order: by each store's first specification in a topological
order of all the plan's specifications (built-on first, ties in brainstorm order), which also orders repositories
that build on each other in both directions. A store is named from its repository even before the approval made it;
the store `state` is one of them, last when it has no specification.

<a id="interface-planStoresOf"></a>

**`planStoresOf`** · `packages/agent-factory/src/plan/plan-store.ts:194-196` · function · ×1 files · ×1 uses

```ts
export function planStoresOf(waves: readonly { plan: string | null }[]): Set<string>
```

The plan stores `waves` name.

<a id="interface-syncConflictText"></a>

**`syncConflictText`** · `packages/agent-factory/src/plan/plan-store.ts:173-175` · function · ×1 files · ×1 uses

```ts
export function syncConflictText(plan: PlanState, conflicts: readonly string[]): string
```

Why a sync's conflict stops its caller, and the merge that resolves it.

<a id="interface-wavePlanSteps"></a>

**`wavePlanSteps`** · `packages/agent-factory/src/plan/plan-store.ts:212-229` · constant · ×1 files · ×1 uses

```ts
export const wavePlanSteps
```

The plan steps of declaring and updating a wave, handed to `declareWave` and `updateWave`; `requireSpecifications` is their look at its goals.

<a id="interface-PlanStoreShare"></a>

**`PlanStoreShare`** · `packages/agent-factory/src/plan/plan-store.ts:99` · type · ×0 files · ×0 uses

```ts
export type PlanStoreShare
```

One store of a plan and the ids of the plan's specifications in its repository.

<a id="interface-requireSpecifications"></a>

**`requireSpecifications`** · `packages/agent-factory/src/plan/plan-store.ts:131-135` · function · ×0 files · ×0 uses

```ts
export async function requireSpecifications(action: string, plan: string, ids: readonly string[]): Promise<void>
```

Throws `invalid` unless every id of `ids` is a specification of `plan`; `action` starts the error's text.

<a id="interface-syncPlanCentral"></a>

**`syncPlanCentral`** · `packages/agent-factory/src/plan/plan-store.ts:165-170` · function · ×0 files · ×0 uses

```ts
export async function syncPlanCentral(plan: PlanState): Promise<{ tip: string; conflicts: string[] }>
```

Brings `plan.target`'s tip into the central branch (`syncCentral`), proven or not: what works on that tip proves it.
The central worktree's uncommitted changes that do not apply on the synced tip fail it; the worktree was reset.
