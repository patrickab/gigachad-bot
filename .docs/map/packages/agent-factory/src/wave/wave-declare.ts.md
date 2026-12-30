# `packages/agent-factory/src/wave/wave-declare.ts`

Creates a new wave of coding tasks with its branch, and adds or replaces tasks in an existing one

A wave is a group of coding tasks sharing one branch that lands on a target branch as a unit. This is what the waves.start and waves.add actions run: it checks the request, fixes the rounds and models the wave will use, creates its branch and log and wakes its runner process. Plan-specific steps are passed in by the caller because the plan code sits above the wave code.

Consumes:
- The repository's stored settings and registration, and the caller's overrides
- For a wave of a plan: the plan's target, specifications and cross-repository dependencies
- The links of the goals a wave serves, to decide whether it starts queued (`wave-links.ts`)
- The gate proof of the target's tip, for a wave that waits for no other and is no fix wave; none for a commit a plan's landing produced, or a wave's merge produced with no gate failed on it since; the caller hands in the plan lookup
- The shared fork of central branches (`central-worktree/fork.ts`), which undoes the new branch when the record, the tasks or the runner's start fails, and the shared clean-up, which decides whether a cancelled wave's branch may be deleted
- For a plan's fix wave: the conflict with the plan's target it resolves, or the mark that it repairs the branch's tip; only the plan's code hands these in, `waves.start` has no such parameter

Provides:
- A wave declared in full or undone: a failure after the fork removes runner, tasks, folder, record and branch, and the thrown error names what could not be removed
- A wave whose base is already known red is declared blocked by `gates`
- Adding tasks, optionally replacing unfinished or cancelled ones, whose successors then wait for the replacement
- Both answer `newPaths`: the paths in the given tasks' `files` and `reads` that the wave's code lacks, never refused for that
- The `reads` of a wave's goal (what its orchestrator starts with), when handed in, are stored with the declaration
- The naming rule of a wave's central branch: target, a dash, and the tag with slashes as dashes
- The rule for a wave's title, also for a later change of it

Invariants:
- Rounds, models and roles are resolved once at declaration and stored with the wave
- A plan's wave takes its target from the plan; when its store has no plan record, the branch checked out in the caller's folder is the target
- Freeing an old branch is the last check, so a refused start leaves that branch as it was; a plan's central branch may already have been synced with the plan's target
- Added tasks are checked and appended under the wave's log lock, so a concurrent stage change cannot lose them
- Cycles, file overlaps and what can never start are judged on the task order as it will stand after replacement
- A wave that serves goals is refused `after`, whoever declares it: its upstreams are the links of its goals
- Whether a wave of goals starts queued is derived here from its goals' links, never given by the caller: any declaration of such a goal waits for its upstreams
- A wave with specifications is recorded under the plan-records lock, after the plan step's look that they still belong to the plan; target sync, proof, fork, task events and the runner's start stay outside that lock

Facts:
- Without a goal the wave's title is the title of its commit and must pass the commit-title check; with a goal it is only shown and needs the conventional form alone, since the orchestrator writes the commit's title
- Task titles must pass the commit-title check, except those of a plan's fix wave, which the factory names
- While its branch exists, a tag can be declared again only when every wave on that branch was cancelled; its unmerged commits survive on a branch renamed with the old wave's id
- A queued wave gets no base proof and no sync of its plan's branch: its base is not the commit it will start on
- `newPaths` is judged at declaration against the target's tip, for added tasks against the wave's central branch before the runner is poked, which may move it
- The replaced task is cancelled only after the new one is recorded, so a failed cancel leaves no gap
- Adding tasks also drops pending ones that can never start; an orchestrating wave stays orchestrating, any other open one goes back to building or queued
- A wave with a goal needs a plan; without a goal it needs tasks and a request
- A plan's fix wave starts on its branch as it is, without sync or base proof: a conflicting target or a red plan branch would hold back the very fix
- A wave queued for its goals' links says `isQueued` in its record and stores no upstreams; links among its own goals do not queue it

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/reads.ts`](../agents/reads.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/models.ts`](../base/models.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](../plan/plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`declareWave`](#interface-declareWave) | function | ×4 | ×4 | Declares a wave (`waves.start`) and pokes its runner; answers its view. | `packages/agent-factory/src/wave/wave-declare.ts:164-257` |
| [`WavePlanSteps`](#interface-WavePlanSteps) | type | ×2 | ×3 | The plan steps of declaring or updating a wave (`WAVE_PLAN_STEPS` in `plan-store.ts`), run where its checks reach them. | `packages/agent-factory/src/wave/wave-declare.ts:147-161` |
| [`waveCentralBranchName`](#interface-waveCentralBranchName) | function | ×2 | ×2 | The name of the central branch of a wave `tag` on `target`: `&lt;target>-&lt;tag with "/" as "-">`. | `packages/agent-factory/src/wave/wave-declare.ts:49-51` |
| [`WaveInput`](#interface-WaveInput) | interface | ×1 | ×1 | What a wave is declared from: `waves.start`'s params, checked by its schema, its tag checked and its repo the primary… | `packages/agent-factory/src/wave/wave-declare.ts:120-141` |
| [`addWaveTasks`](#interface-addWaveTasks) | function | ×1 | ×1 | Adds `tasks` (`waves.add`'s, unchecked specs) to the wave `waveId` names and pokes its runner; answers its view and… | `packages/agent-factory/src/wave/wave-declare.ts:260-309` |
| [`refuseNamedUpstreams`](#interface-refuseNamedUpstreams) | function | ×1 | ×1 | Refuses `after` for a wave that serves goals: what it waits for follows from its goals' links, a second list would… | `packages/agent-factory/src/wave/wave-declare.ts:105-108` |
| [`requireWaveTitle`](#interface-requireWaveTitle) | function | ×1 | ×1 | Refuses a wave's title as `invalid`: without a goal it is the title of the wave's commit; with one it is only shown, as… | `packages/agent-factory/src/wave/wave-declare.ts:114-117` |
| [`specificationIds`](#interface-specificationIds) | function | ×1 | ×1 | A `specifications` param: specification ids, duplicates dropped, order kept; undefined when not given. | `packages/agent-factory/src/wave/wave-declare.ts:97-102` |
| [`DeclareContext`](#interface-DeclareContext) | type | ×0 | ×0 | Who declares: `cwd` names the target of a wave without a plan (its checked-out branch). | `packages/agent-factory/src/wave/wave-declare.ts:144` |

<a id="interface-declareWave"></a>

**`declareWave`** · `packages/agent-factory/src/wave/wave-declare.ts:164-257` · function · ×4 files · ×4 uses

```ts
export async function declareWave(params: WaveInput, { cwd, env, origin }: DeclareContext, planSteps: WavePlanSteps)
```

Declares a wave (`waves.start`) and pokes its runner; answers its view.

<a id="interface-WavePlanSteps"></a>

**`WavePlanSteps`** · `packages/agent-factory/src/wave/wave-declare.ts:147-161` · type · ×2 files · ×3 uses

```ts
export type WavePlanSteps
```

The plan steps of declaring or updating a wave (`WAVE_PLAN_STEPS` in `plan-store.ts`), run where its checks reach them.

<a id="interface-waveCentralBranchName"></a>

**`waveCentralBranchName`** · `packages/agent-factory/src/wave/wave-declare.ts:49-51` · function · ×2 files · ×2 uses

```ts
export function waveCentralBranchName(target: string, tag: string): string
```

The name of the central branch of a wave `tag` on `target`: `<target>-<tag with "/" as "-">`.

<a id="interface-WaveInput"></a>

**`WaveInput`** · `packages/agent-factory/src/wave/wave-declare.ts:120-141` · interface · ×1 files · ×1 uses

```ts
export interface WaveInput
```

What a wave is declared from: `waves.start`'s params, checked by its schema, its tag checked and its repo the primary checkout.

<a id="interface-addWaveTasks"></a>

**`addWaveTasks`** · `packages/agent-factory/src/wave/wave-declare.ts:260-309` · function · ×1 files · ×1 uses

```ts
export async function addWaveTasks(waveId: string, tasks: unknown[], env: RunnerEnv | undefined)
```

Adds `tasks` (`waves.add`'s, unchecked specs) to the wave `waveId` names and pokes its runner; answers its view and `newPaths`.

<a id="interface-refuseNamedUpstreams"></a>

**`refuseNamedUpstreams`** · `packages/agent-factory/src/wave/wave-declare.ts:105-108` · function · ×1 files · ×1 uses

```ts
export function refuseNamedUpstreams(action: string, after: readonly string[] | undefined, specifications: readonly string[] | undefined): void
```

Refuses `after` for a wave that serves goals: what it waits for follows from its goals' links, a second list would contradict them.

<a id="interface-requireWaveTitle"></a>

**`requireWaveTitle`** · `packages/agent-factory/src/wave/wave-declare.ts:114-117` · function · ×1 files · ×1 uses

```ts
export function requireWaveTitle(action: string, title: string, goal: string | undefined): void
```

Refuses a wave's title as `invalid`: without a goal it is the title of the wave's commit; with one it is only shown,
as the orchestrator writes the commit's title, and needs the conventional form alone.

<a id="interface-specificationIds"></a>

**`specificationIds`** · `packages/agent-factory/src/wave/wave-declare.ts:97-102` · function · ×1 files · ×1 uses

```ts
export function specificationIds(action: string, specifications: unknown): string[] | undefined
```

A `specifications` param: specification ids, duplicates dropped, order kept; undefined when not given.

<a id="interface-DeclareContext"></a>

**`DeclareContext`** · `packages/agent-factory/src/wave/wave-declare.ts:144` · type · ×0 files · ×0 uses

```ts
export type DeclareContext
```

Who declares: `cwd` names the target of a wave without a plan (its checked-out branch).
