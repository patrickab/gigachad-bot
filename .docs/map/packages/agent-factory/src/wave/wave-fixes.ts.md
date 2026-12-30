# `packages/agent-factory/src/wave/wave-fixes.ts`

Builds the repair tasks the factory adds by itself: for merge conflicts and for the final reviewer's findings.

When a wave (a group of coding tasks sharing one branch) conflicts with its target or a branch it builds on, or its reviewer asks for a fix, it gets one more task instead of stopping. The wave's branch stays free of conflict markers meanwhile, because other coders work from it. A plan's conflict with its target is prepared here too, for a wave the plan declares; the fix of a plan's landing stop is in `plan-landing.ts`.

Consumes:
- The wave's branch, the target's tip and the conflicting commit in git, merged without a worktree
- The wave's fold: earlier conflicts, minors tasks, fix count and task keys
- The protected paths in factory.yaml, of the target's tip and of the merge the task starts on

Provides:
- The events that add a conflict task or a reviewer fix task, or nothing once the limit is used up
- How a conflict task starts: on the wave's branch with the conflicting commit merged in and the markers left
- The refusal of a conflict task, naming the files, when a conflicting file is protected
- Why a wave blocks for a conflict task that was cancelled
- The conflict of a plan's branch with its target and the request for its fix
- The text a fix request says about a factory.yaml in conflict
- The commit a carried minors task still waits for because the wave's branch lacks it

Invariants:
- A conflict's start commit is merged from all merge bases, as a sync merges
- The start commit never holds factory.yaml with markers: in conflict it is the central branch's version

Facts:
- The titles of these tasks are display names, not commit titles: the coder, who knows what the fix changed, titles its commit
- The cap on conflict tasks of review and merge is counted per conflicting commit, so a target that moved starts a new count; a sync's do not count
- A sync conflict that is none any more, the branch having moved, gives no task; a review's or merge's still gives one, naming the files the caller passed
- A wave blocks for a cancelled conflict task once: a block for a conflict logged after that conflict lets the next look go on to the review
- A protection only the merged factory.yaml adds also stops a conflict task, since its coder works by that file
- A file one side deleted carries no conflict markers, so the task's request lists those files separately
- No marker shows a conflict in factory.yaml, so the task's request names the commits of the other versions
- Reviewer fix tasks are capped at 3 per wave and run on the small model tier unless one is given; the conflict cap lives with the task states

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](../plan/plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProtectedConflictError`](#interface-ProtectedConflictError) | class | ×4 | ×6 | A conflict no agent may resolve: the conflicting `files` are protected. The message says what to do by hand. | `packages/agent-factory/src/wave/wave-fixes.ts:26-30` |
| [`conflictTask`](#interface-conflictTask) | function | ×2 | ×3 | The events that make a conflict work of the wave: a `conflict` event (the central branch's tip `head`, the commit… | `packages/agent-factory/src/wave/wave-fixes.ts:66-86` |
| [`missingCode`](#interface-missingCode) | function | ×2 | ×2 | The commit the carried minors task `key` is about while the wave's branch lacks it; null once the task may start. A… | `packages/agent-factory/src/wave/wave-fixes.ts:92-96` |
| [`PlanConflict`](#interface-PlanConflict) | type | ×1 | ×1 | A plan's conflict with its target as a wave is declared with it (`WaveInput.conflict`), and what its first task's coder… | `packages/agent-factory/src/wave/wave-fixes.ts:99` |
| [`REVIEWER_FIX_CAP`](#interface-REVIEWER_FIX_CAP) | constant | ×1 | ×1 | How many fix tasks the factory adds from a wave's fit findings; past it the wave blocks, `rejected`. | `packages/agent-factory/src/wave/wave-fixes.ts:183` |
| [`cancelledConflictDetail`](#interface-cancelledConflictDetail) | function | ×1 | ×1 | Why a wave that is to be reviewed blocks instead: a conflict's task was cancelled and the central branch lacks its… | `packages/agent-factory/src/wave/wave-fixes.ts:165-171` |
| [`configConflictText`](#interface-configConflictText) | function | ×1 | ×1 | What a fix task's request says about a `factory.yaml` in conflict: the version its worktree holds (`kept`) and where… | `packages/agent-factory/src/wave/wave-fixes.ts:39-47` |
| [`conflictStart`](#interface-conflictStart) | function | ×1 | ×1 | How the task of a conflict starts (`LaunchInput`): on the central branch's `head`, its one parent, with the conflicting… | `packages/agent-factory/src/wave/wave-fixes.ts:177-180` |
| [`planConflict`](#interface-planConflict) | function | ×1 | ×1 | The conflict of a plan's central branch, as it is now, with the commit `onto` of its target. | `packages/agent-factory/src/wave/wave-fixes.ts:106-116` |
| [`reviewerFixEvents`](#interface-reviewerFixEvents) | function | ×1 | ×1 | The events of a fit pass's fix task: a pending task `fix-&lt;n>` (a `tasks` event `by: "reviewer"`); null once the wave… | `packages/agent-factory/src/wave/wave-fixes.ts:189-198` |

<a id="interface-ProtectedConflictError"></a>

**`ProtectedConflictError`** · `packages/agent-factory/src/wave/wave-fixes.ts:26-30` · class · ×4 files · ×6 uses

```ts
export class ProtectedConflictError extends Error
```

A conflict no agent may resolve: the conflicting `files` are protected. The message says what to do by hand.

<a id="interface-conflictTask"></a>

**`conflictTask`** · `packages/agent-factory/src/wave/wave-fixes.ts:66-86` · function · ×2 files · ×3 uses

```ts
export async function conflictTask(fold: WaveFold, phase: WaveConflict["phase"], files: readonly string[], conflict?: SyncConflict, label = fold.target): Promise<{ key: string; events: NewWaveEvent[] } | null>
```

The events that make a conflict work of the wave: a `conflict` event (the central branch's tip `head`, the commit
`onto` that did not merge, the conflicting files of their merge, else `files`) and the task `conflict-<n>` that
resolves it, its request naming the files and the subjects of both sides' commits.
- Null once the wave's review and merge had `CONFLICT_TASKS` with this same `onto`: the conflict blocks it. Those of
  syncs do not count
- Null for a sync's conflict that is none any more: the branch moved since
- Throws `ProtectedConflictError` when a conflicting file is protected

Parameters
----------
conflict : SyncConflict | undefined
    SyncConflict -> what a sync met
    undefined -> the target's tip
label : string
    What the request calls the branch the commit is of.

<a id="interface-missingCode"></a>

**`missingCode`** · `packages/agent-factory/src/wave/wave-fixes.ts:92-96` · function · ×2 files · ×2 uses

```ts
export async function missingCode(fold: WaveFold, key: string): Promise<string | null>
```

The commit the carried minors task `key` is about while the wave's branch lacks it; null once the task may start. A
conflict task made for the commit has the wave to itself while open, and once it ended nothing else brings the commit.

<a id="interface-PlanConflict"></a>

**`PlanConflict`** · `packages/agent-factory/src/wave/wave-fixes.ts:99` · type · ×1 files · ×1 uses

```ts
export type PlanConflict
```

A plan's conflict with its target as a wave is declared with it (`WaveInput.conflict`), and what its first task's coder reads.

<a id="interface-REVIEWER_FIX_CAP"></a>

**`REVIEWER_FIX_CAP`** · `packages/agent-factory/src/wave/wave-fixes.ts:183` · constant · ×1 files · ×1 uses

```ts
export const REVIEWER_FIX_CAP
```

How many fix tasks the factory adds from a wave's fit findings; past it the wave blocks, `rejected`.

<a id="interface-cancelledConflictDetail"></a>

**`cancelledConflictDetail`** · `packages/agent-factory/src/wave/wave-fixes.ts:165-171` · function · ×1 files · ×1 uses

```ts
export async function cancelledConflictDetail(fold: WaveFold, states: TaskStates, events: readonly WaveEvent[]): Promise<string | null>
```

Why a wave that is to be reviewed blocks instead: a conflict's task was cancelled and the central branch lacks its
commit. Null when none was, or when the wave blocked on a conflict since: `waves.retry` then tries it again.

<a id="interface-configConflictText"></a>

**`configConflictText`** · `packages/agent-factory/src/wave/wave-fixes.ts:39-47` · function · ×1 files · ×1 uses

```ts
export async function configConflictText(repo: string, { kept, other, mergeBase }: { kept: ConfigSide; other: ConfigSide; mergeBase: string }): Promise<string>
```

What a fix task's request says about a `factory.yaml` in conflict: the version its worktree holds (`kept`) and where the others are.

<a id="interface-conflictStart"></a>

**`conflictStart`** · `packages/agent-factory/src/wave/wave-fixes.ts:177-180` · function · ×1 files · ×1 uses

```ts
export async function conflictStart({ repo }: WaveFold, { head, onto }: WaveConflict): Promise<Pick<LaunchInput, "base" | "mergesIn">>
```

How the task of a conflict starts (`LaunchInput`): on the central branch's `head`, its one parent, with the conflicting
commit `onto` merged in and the conflict markers left.

<a id="interface-planConflict"></a>

**`planConflict`** · `packages/agent-factory/src/wave/wave-fixes.ts:106-116` · function · ×1 files · ×1 uses

```ts
export async function planConflict({ repo, branch, target }: CentralBranch, { from, commit: onto }: SyncConflict): Promise<PlanConflict | null>
```

The conflict of a plan's central branch, as it is now, with the commit `onto` of its target.
- Null when they do not conflict any more
- Throws `ProtectedConflictError` when a conflicting file is protected

<a id="interface-reviewerFixEvents"></a>

**`reviewerFixEvents`** · `packages/agent-factory/src/wave/wave-fixes.ts:189-198` · function · ×1 files · ×1 uses

```ts
export function reviewerFixEvents(fold: WaveFold, fix: { title: string; request: string; model?: Tier }): { key: string; events: NewWaveEvent[] } | null
```

The events of a fit pass's fix task: a pending task `fix-<n>` (a `tasks` event `by: "reviewer"`); null once the wave
has its `REVIEWER_FIX_CAP` of them. `fold` is the wave under its log lock.
