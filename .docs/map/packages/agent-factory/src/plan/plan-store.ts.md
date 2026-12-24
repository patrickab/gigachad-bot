# `packages/agent-factory/src/plan/plan-store.ts`

Creates and reads a plan's store, branch and specifications, and merges the target branch into the plan's branch.

Each plan has one store per repository, with a central branch and worktree on which its waves build. This file sets them up, answers questions about a plan's specifications and waves, and holds the one way a plan's central branch or a wave branch gets its source merged in while work goes on. Approval, landing, wave start and retry, and target sync all build on it.

Consumes:
- The plan record and the specifications in the brainstorm that the plan names
- The branch checked out in the repository at creation: it becomes the plan's target
- The start's refusals in `plan-startable.ts`, run before the claim: they keep a foreign branch of the plan's name from being taken for a leftover
- The shared fork of central branches (`central/fork.ts`), which makes the branch and worktree and undoes them when the store or its log cannot be written
- The merge step's guarded branch move, which takes the branch's worktree along

Provides:
- A new plan store named `<repo dir>/<plan name>`, whose branch has the plan's name
- The order in which a plan's stores land, built-on repositories first
- The Markdown of a specification that serves as its wave's goal
- The plan-specific steps that declaring, updating and retrying a wave need
- Whether a plan has landed with no wave declared since

Invariants:
- A store is created only after the plan record claimed it: creation deletes an existing branch of the plan's name as a leftover
- A leftover branch is refused, never deleted, when it holds commits its target lacks or its worktree holds uncommitted changes that git does not ignore
- The sync of central and wave branches with their source lives here; task and workspace worktrees sync in `task/worktree-sync.ts`, and a landing merges a target that moved meanwhile in `task/merge.ts`
- A sync never rewrites the branch: nothing, a fast-forward, or a merge commit with the branch as first parent
- A branch that moved during a sync is read again, up to a fixed number of attempts

State:
- The central branch and its worktree in the repository; the plan's identity is in the store's plan log

Facts:
- A store exists as a plan only once its plan log has a declaration
- Any change of the specification Markdown changes, at the next approval, the goal of every specification's wave that still takes one: not reviewing, merging, merged or cancelled
- `map` and `brainstorm` are no valid plan names: stores of these names exist per repository
- A cycle among specifications written after the approval makes the landing order throw
- A sync conflict is an answer and not an error: the caller decides what to do with it
- Uncommitted worktree changes that do not apply on the synced tip fail the plan's sync; the landing uses the variant that answers them instead
- The last ended wave is meaningful only when a wave is final: with open waves alone it still answers one of them

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/waves-list-sample.ts`](../../scripts/waves-list-sample.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](feedback.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/plan/target-sync.ts`](target-sync.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lastEndedWave`](#interface-lastEndedWave) | function | ×5 | ×7 | The wave whose final stage came last; undefined for no wave. | `packages/agent-factory/src/plan/plan-store.ts:261-265` |
| [`WAVE_PLAN_STEPS`](#interface-WAVE_PLAN_STEPS) | constant | ×3 | ×5 | The plan steps of declaring and updating a plan's wave, handed to `declareWave` and `updateWave`. | `packages/agent-factory/src/plan/plan-store.ts:237-245` |
| [`isPlanLanded`](#interface-isPlanLanded) | function | ×3 | ×4 | `isLandedWith` for a caller that has not read the store's waves: it reads every wave record. | `packages/agent-factory/src/plan/plan-store.ts:275-279` |
| [`planRecordOf`](#interface-planRecordOf) | function | ×3 | ×3 | The plan record of `plan` in the brainstorm of `plan.brainstormRepo`. | `packages/agent-factory/src/plan/plan-store.ts:38-44` |
| [`planSpecifications`](#interface-planSpecifications) | function | ×3 | ×3 | The specifications of the plan store `plan` for its own repository, in brainstorm order; `not_found` without a plan… | `packages/agent-factory/src/plan/plan-store.ts:66-71` |
| [`wavesOfPlan`](#interface-wavesOfPlan) | function | ×3 | ×3 | The waves of the plan, oldest first. | `packages/agent-factory/src/plan/plan-store.ts:256-258` |
| [`createPlanStore`](#interface-createPlanStore) | function | ×2 | ×2 | The plan store `&lt;basename(repo)>/&lt;planName>` with its central branch `planName` off the branch checked out in `repo`,… | `packages/agent-factory/src/plan/plan-store.ts:147-168` |
| [`planNamesByStore`](#interface-planNamesByStore) | function | ×2 | ×2 | The plan name each store in the plan records' `factory_plans` belongs to: that of the first record claiming it. | `packages/agent-factory/src/plan/plan-store.ts:29-35` |
| [`specificationMarkdown`](#interface-specificationMarkdown) | function | ×2 | ×3 | What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,… | `packages/agent-factory/src/plan/plan-store.ts:121-125` |
| [`specificationRepo`](#interface-specificationRepo) | function | ×2 | ×2 | The primary checkout of a specification item's repository; its `""` names the brainstorm's own. | `packages/agent-factory/src/plan/plan-store.ts:47-52` |
| [`syncCentral`](#interface-syncCentral) | function | ×2 | ×4 | `syncPlanBranch` of any branch and its source that answers the move `CHECKOUT_RESET_EXIT` ended (`resetMove`, branch… | `packages/agent-factory/src/plan/plan-store.ts:197-214` |
| [`tipOf`](#interface-tipOf) | function | ×2 | ×6 | The commit `branch` of the plan's repository points at. | `packages/agent-factory/src/plan/plan-store.ts:282-284` |
| [`waveRetryBase`](#interface-waveRetryBase) | function | ×2 | ×2 | The tip of a wave's target a `waves.retry` works from: a plan's central branch synced first, `conflict` when that sync… | `packages/agent-factory/src/plan/plan-store.ts:248-253` |
| [`ForkedBranch`](#interface-ForkedBranch) | type | ×1 | ×1 | A branch and its source (`target`): a plan's central branch, or a wave's branch on its central or the repository target. | `packages/agent-factory/src/plan/plan-store.ts:174` |
| [`isLandedWith`](#interface-isLandedWith) | function | ×1 | ×1 | Whether `plan` landed and none of `waves`, all of its store, was declared since, which would reopen it; false for a… | `packages/agent-factory/src/plan/plan-store.ts:268-272` |
| [`manualTargetMergeText`](#interface-manualTargetMergeText) | function | ×1 | ×1 | How an agent merges the plan's target into its central branch itself: in a temporary worktree, since a landing or sync… | `packages/agent-factory/src/plan/plan-store.ts:225-234` |
| [`planSpecificationOf`](#interface-planSpecificationOf) | function | ×1 | ×1 | The specification item of `brainstorm` as a `PlanSpecification`. | `packages/agent-factory/src/plan/plan-store.ts:60-63` |
| [`planStoresInLandingOrder`](#interface-planStoresInLandingOrder) | function | ×1 | ×1 | Every store of the plan `state` belongs to, in landing order: by each store's first specification in a topological… | `packages/agent-factory/src/plan/plan-store.ts:89-98` |
| [`primaryRepo`](#interface-primaryRepo) | function | ×1 | ×2 | The primary checkout of the repository the absolute path `repo` is in. | `packages/agent-factory/src/plan/plan-store.ts:55-57` |
| [`removeLeftoverBranch`](#interface-removeLeftoverBranch) | function | ×1 | ×1 | Removes `branch` and its worktree, the rest of a creation that was cut off; refused when it holds commits `base` lacks. | `packages/agent-factory/src/plan/plan-store.ts:135-141` |
| [`syncConflictText`](#interface-syncConflictText) | function | ×1 | ×2 | Why a sync's conflict stops its caller, and the merge that resolves it. | `packages/agent-factory/src/plan/plan-store.ts:217-219` |
| [`syncMoveError`](#interface-syncMoveError) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/plan-store.ts:189-191` |
| [`PlanStoreShare`](#interface-PlanStoreShare) | type | ×0 | ×0 | One store of a plan and the ids of the plan's specifications in its repository. | `packages/agent-factory/src/plan/plan-store.ts:81` |
| [`requireSpecifications`](#interface-requireSpecifications) | function | ×0 | ×0 | Throws `invalid` unless every id of `ids` is a specification of `plan`; `action` starts the error's text. | `packages/agent-factory/src/plan/plan-store.ts:128-132` |
| [`syncPlanBranch`](#interface-syncPlanBranch) | function | ×0 | ×0 | Brings `plan.target`'s tip into the central branch: nothing when central holds it already, a fast-forward when central… | `packages/agent-factory/src/plan/plan-store.ts:183-187` |

<a id="interface-lastEndedWave"></a>

**`lastEndedWave`** · `packages/agent-factory/src/plan/plan-store.ts:261-265` · function · ×5 files · ×7 uses

```ts
export function lastEndedWave(waves: WaveFile[]): WaveFile | undefined
```

The wave whose final stage came last; undefined for no wave.

<a id="interface-WAVE_PLAN_STEPS"></a>

**`WAVE_PLAN_STEPS`** · `packages/agent-factory/src/plan/plan-store.ts:237-245` · constant · ×3 files · ×5 uses

```ts
export const WAVE_PLAN_STEPS: WavePlanSteps
```

The plan steps of declaring and updating a plan's wave, handed to `declareWave` and `updateWave`.

<a id="interface-isPlanLanded"></a>

**`isPlanLanded`** · `packages/agent-factory/src/plan/plan-store.ts:275-279` · function · ×3 files · ×4 uses

```ts
export async function isPlanLanded(store: string): Promise<boolean>
```

`isLandedWith` for a caller that has not read the store's waves: it reads every wave record.

<a id="interface-planRecordOf"></a>

**`planRecordOf`** · `packages/agent-factory/src/plan/plan-store.ts:38-44` · function · ×3 files · ×3 uses

```ts
export async function planRecordOf(plan: PlanState): Promise<{ brainstorm: Brainstorm; record: Item }>
```

The plan record of `plan` in the brainstorm of `plan.brainstormRepo`.

<a id="interface-planSpecifications"></a>

**`planSpecifications`** · `packages/agent-factory/src/plan/plan-store.ts:66-71` · function · ×3 files · ×3 uses

```ts
export async function planSpecifications(plan: string): Promise<PlanSpecification[]>
```

The specifications of the plan store `plan` for its own repository, in brainstorm order; `not_found` without a plan record.

<a id="interface-wavesOfPlan"></a>

**`wavesOfPlan`** · `packages/agent-factory/src/plan/plan-store.ts:256-258` · function · ×3 files · ×3 uses

```ts
export async function wavesOfPlan(plan: PlanState): Promise<WaveFile[]>
```

The waves of the plan, oldest first.

<a id="interface-createPlanStore"></a>

**`createPlanStore`** · `packages/agent-factory/src/plan/plan-store.ts:147-168` · function · ×2 files · ×2 uses

```ts
export async function createPlanStore(repo: string, planName: string, brainstormRepo: string, origin: string | undefined): Promise<PlanState>
```

The plan store `<basename(repo)>/<planName>` with its central branch `planName` off the branch checked out in `repo`, its
worktree and plan log. Replaces what a creation that was cut off left; the caller holds the claim on the store.

<a id="interface-planNamesByStore"></a>

**`planNamesByStore`** · `packages/agent-factory/src/plan/plan-store.ts:29-35` · function · ×2 files · ×2 uses

```ts
export function planNamesByStore(planRecords: readonly Item[]): Map<string, string>
```

The plan name each store in the plan records' `factory_plans` belongs to: that of the first record claiming it.

<a id="interface-specificationMarkdown"></a>

**`specificationMarkdown`** · `packages/agent-factory/src/plan/plan-store.ts:121-125` · function · ×2 files · ×3 uses

```ts
export function specificationMarkdown(specification: PlanSpecification): string
```

What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,
Requirements and Constraints as bullets, each only with entries.
- The approval compares an open wave's goal with this render: any change of it changes every open wave's goal

<a id="interface-specificationRepo"></a>

**`specificationRepo`** · `packages/agent-factory/src/plan/plan-store.ts:47-52` · function · ×2 files · ×2 uses

```ts
export async function specificationRepo(brainstorm: Brainstorm, item: Item): Promise<string>
```

The primary checkout of a specification item's repository; its `""` names the brainstorm's own.

<a id="interface-syncCentral"></a>

**`syncCentral`** · `packages/agent-factory/src/plan/plan-store.ts:197-214` · function · ×2 files · ×4 uses

```ts
export async function syncCentral(forked: ForkedBranch, sourceCommit?: string): Promise<PlanSync & { resetMove: CommandResult | null }>
```

`syncPlanBranch` of any branch and its source that answers the move `CHECKOUT_RESET_EXIT` ended (`resetMove`, branch
unchanged) instead of failing. `sourceCommit` is merged instead of the source's tip (a gated commit of it).

<a id="interface-tipOf"></a>

**`tipOf`** · `packages/agent-factory/src/plan/plan-store.ts:282-284` · function · ×2 files · ×6 uses

```ts
export function tipOf({ repo }: Pick<PlanState, "repo">, branch: string): Promise<string>
```

The commit `branch` of the plan's repository points at.

<a id="interface-waveRetryBase"></a>

**`waveRetryBase`** · `packages/agent-factory/src/plan/plan-store.ts:248-253` · function · ×2 files · ×2 uses

```ts
export async function waveRetryBase(declaration: WaveDeclaration): Promise<{ commit: string; conflict: string | null }>
```

The tip of a wave's target a `waves.retry` works from: a plan's central branch synced first, `conflict` when that sync conflicts.

<a id="interface-ForkedBranch"></a>

**`ForkedBranch`** · `packages/agent-factory/src/plan/plan-store.ts:174` · type · ×1 files · ×1 uses

```ts
export type ForkedBranch
```

A branch and its source (`target`): a plan's central branch, or a wave's branch on its central or the repository target.

<a id="interface-isLandedWith"></a>

**`isLandedWith`** · `packages/agent-factory/src/plan/plan-store.ts:268-272` · function · ×1 files · ×1 uses

```ts
export function isLandedWith(plan: PlanState | null, waves: readonly WaveFile[]): boolean
```

Whether `plan` landed and none of `waves`, all of its store, was declared since, which would reopen it; false for a store without a plan.

<a id="interface-manualTargetMergeText"></a>

**`manualTargetMergeText`** · `packages/agent-factory/src/plan/plan-store.ts:225-234` · function · ×1 files · ×1 uses

```ts
export function manualTargetMergeText({ repo, branch, target, worktree }: PlanState): string
```

How an agent merges the plan's target into its central branch itself: in a temporary worktree, since a landing or
sync that runs meanwhile resets the plan's worktree and loses edits made there.

<a id="interface-planSpecificationOf"></a>

**`planSpecificationOf`** · `packages/agent-factory/src/plan/plan-store.ts:60-63` · function · ×1 files · ×1 uses

```ts
export async function planSpecificationOf(brainstorm: Brainstorm, item: Item): Promise<PlanSpecification>
```

The specification item of `brainstorm` as a `PlanSpecification`.

<a id="interface-planStoresInLandingOrder"></a>

**`planStoresInLandingOrder`** · `packages/agent-factory/src/plan/plan-store.ts:89-98` · function · ×1 files · ×1 uses

```ts
export async function planStoresInLandingOrder(state: PlanState): Promise<PlanStoreShare[]>
```

Every store of the plan `state` belongs to, in landing order: by each store's first specification in a topological
order of all the plan's specifications (built-on first, ties in brainstorm order), which also orders repositories
that build on each other in both directions. A store is named from its repository even before the approval made it;
the store `state` is one of them, last when it has no specification.

<a id="interface-primaryRepo"></a>

**`primaryRepo`** · `packages/agent-factory/src/plan/plan-store.ts:55-57` · function · ×1 files · ×2 uses

```ts
export async function primaryRepo(repo: string): Promise<string>
```

The primary checkout of the repository the absolute path `repo` is in.

<a id="interface-removeLeftoverBranch"></a>

**`removeLeftoverBranch`** · `packages/agent-factory/src/plan/plan-store.ts:135-141` · function · ×1 files · ×1 uses

```ts
export async function removeLeftoverBranch(repo: string, branch: string, base: string): Promise<void>
```

Removes `branch` and its worktree, the rest of a creation that was cut off; refused when it holds commits `base` lacks.

<a id="interface-syncConflictText"></a>

**`syncConflictText`** · `packages/agent-factory/src/plan/plan-store.ts:217-219` · function · ×1 files · ×2 uses

```ts
export function syncConflictText(plan: PlanState, conflicts: readonly string[]): string
```

Why a sync's conflict stops its caller, and the merge that resolves it.

<a id="interface-syncMoveError"></a>

**`syncMoveError`** · `packages/agent-factory/src/plan/plan-store.ts:189-191` · function · ×1 files · ×1 uses

```ts
export function syncMoveError({ branch, target }: ForkedBranch, moved: CommandResult): FactoryError
```

<a id="interface-PlanStoreShare"></a>

**`PlanStoreShare`** · `packages/agent-factory/src/plan/plan-store.ts:81` · type · ×0 files · ×0 uses

```ts
export type PlanStoreShare
```

One store of a plan and the ids of the plan's specifications in its repository.

<a id="interface-requireSpecifications"></a>

**`requireSpecifications`** · `packages/agent-factory/src/plan/plan-store.ts:128-132` · function · ×0 files · ×0 uses

```ts
export async function requireSpecifications(action: string, plan: string, ids: readonly string[]): Promise<void>
```

Throws `invalid` unless every id of `ids` is a specification of `plan`; `action` starts the error's text.

<a id="interface-syncPlanBranch"></a>

**`syncPlanBranch`** · `packages/agent-factory/src/plan/plan-store.ts:183-187` · function · ×0 files · ×0 uses

```ts
export async function syncPlanBranch(plan: PlanState): Promise<PlanSync>
```

Brings `plan.target`'s tip into the central branch: nothing when central holds it already, a fast-forward when central
has no commits of its own, else one merge commit (first parent central, second the target) built without a worktree.
- The branch moves through the merge step's guarded move (`moveBranch`): the plan's worktree follows it
- A central branch that moved meanwhile (a wave merged into it) is read again, `MERGE_ATTEMPTS` times at most
- The plan worktree's uncommitted changes that do not apply on the synced tip fail it; the worktree was reset
