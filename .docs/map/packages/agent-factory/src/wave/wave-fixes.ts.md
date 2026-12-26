# `packages/agent-factory/src/wave/wave-fixes.ts`

Builds the repair tasks the factory adds by itself: for merge conflicts and for the final reviewer's findings

When a wave (a group of coding tasks sharing one branch) conflicts with its target or another branch it builds on, or its final review rejects it, it gets one more task instead of stopping. Syncs, the review and the merge ask here for a conflict's task. The wave's branch stays free of conflict markers meanwhile, because other coders work from it.

Consumes:
- The wave's branch, the target's tip and the conflicting commit in git, merged without a worktree
- The wave's log fold: earlier conflicts, fix count and existing task keys
- The protected paths in factory.yaml, of the target's tip and of the merge the task starts on

Provides:
- The events that add a conflict task or a reviewer fix task, or nothing once the wave's limit is used up
- How a conflict task starts: on the wave's branch with the conflicting commit merged in and the markers left
- The refusal of a conflict task, naming the files, when a conflicting file is protected
- Whether a conflict task is still open, and why a wave blocks for one that was cancelled
- For a conflict of an earlier release: the move of the wave's branch onto the target and its undo
- The conflict of a plan's branch with its target and the request for its fix, for a wave the plan declares: `planConflict`

Invariants:
- A conflict's start commit is merged from all merge bases, as a sync merges; a wave on a stack commit of an earlier release merges as its review does
- The start commit never holds factory.yaml with markers: in conflict it is the side merged into, the wave's, or the target's for a conflict of an earlier release
- A `conflict` event without `from` is of an earlier release; every new one names it
- An earlier release's branch is moved only from the exact tip the conflict recorded, and never while a worktree has it checked out
- After a cancelled conflict task of an earlier release the branch must return to the wave's own commits: otherwise a review sees an empty diff

Facts:
- The cap on conflict tasks counts those of review and merge; a sync's do not count, each comes from a new commit
- A sync conflict that the wave's own merge does not meet gives no task
- A wave blocks for a cancelled conflict task once: a block for a conflict logged after that conflict lets the next look go on to the review
- A protection only the wave itself adds also stops a conflict task, since its coder works by the factory.yaml it starts on
- A file one side deleted carries no conflict markers, so the task's request lists those files separately
- No marker shows a conflict in factory.yaml, so the task's request names the commits of the other versions
- Reviewer fix tasks are capped at 3 per wave and run on the small model tier unless one is given; the conflict cap lives with the task states
- wave-cancel.ts matches the words "checked out" in the undo's text to detect a failure
- Rendered map files the globs do not match are no reason to refuse a conflict task

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](../plan/plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openConflict`](#interface-openConflict) | function | ×5 | ×6 | The conflict whose task is neither done nor cancelled; null: none. | `packages/agent-factory/src/wave/wave-fixes.ts:158-161` |
| [`ProtectedConflictError`](#interface-ProtectedConflictError) | class | ×4 | ×6 | A conflict no agent may resolve: the conflicting `files` are protected. The message says what to do by hand. | `packages/agent-factory/src/wave/wave-fixes.ts:29-33` |
| [`conflictTask`](#interface-conflictTask) | function | ×2 | ×3 | The events that make a conflict work of the wave: a `conflict` event (the central branch's tip `head`, the commit… | `packages/agent-factory/src/wave/wave-fixes.ts:69-90` |
| [`undoConflictBranch`](#interface-undoConflictBranch) | function | ×2 | ×2 | `restoreConflictBranch` for a wave that rests afterwards: the detail of its block, null when nothing was to undo. | `packages/agent-factory/src/wave/wave-fixes.ts:226-228` |
| [`PlanConflict`](#interface-PlanConflict) | type | ×1 | ×1 | A plan's conflict with its target as a wave is declared with it (`WaveInput.conflict`), and what its first task's coder… | `packages/agent-factory/src/wave/wave-fixes.ts:93` |
| [`REVIEWER_FIX_CAP`](#interface-REVIEWER_FIX_CAP) | constant | ×1 | ×1 | How many `fix:` tasks the factory adds from a wave's fit findings; past it the wave blocks, `rejected`. | `packages/agent-factory/src/wave/wave-fixes.ts:242` |
| [`cancelledConflictDetail`](#interface-cancelledConflictDetail) | function | ×1 | ×1 | Why a wave that is to be reviewed blocks instead: a conflict's task was cancelled and the central branch lacks its… | `packages/agent-factory/src/wave/wave-fixes.ts:172-178` |
| [`configConflictText`](#interface-configConflictText) | function | ×1 | ×1 | What a fix task's request says about a `factory.yaml` in conflict: the version its worktree holds (`kept`) and where… | `packages/agent-factory/src/wave/wave-fixes.ts:42-50` |
| [`conflictStart`](#interface-conflictStart) | function | ×1 | ×1 | How the task of a conflict starts (`LaunchInput`); one of an earlier release moves the central branch first. | `packages/agent-factory/src/wave/wave-fixes.ts:184-188` |
| [`planConflict`](#interface-planConflict) | function | ×1 | ×1 | The conflict of a plan's central branch, as it is now, with the commit `onto` of its target. | `packages/agent-factory/src/wave/wave-fixes.ts:100-110` |
| [`restoreConflictBranch`](#interface-restoreConflictBranch) | function | ×1 | ×1 | For a conflict of an earlier release: the latest conflict's task was cancelled or removed while the wave's central… | `packages/agent-factory/src/wave/wave-fixes.ts:209-223` |
| [`reviewerFixEvents`](#interface-reviewerFixEvents) | function | ×1 | ×1 | The events of a fit pass's `fix:` task: a pending task `fix-&lt;n>` titled `fix: ...` (a `tasks` event `by: "reviewer"`);… | `packages/agent-factory/src/wave/wave-fixes.ts:248-258` |
| [`markersCommit`](#interface-markersCommit) | function | ×0 | ×0 | The commit a conflict task's branch starts on: the central branch's `head` with the conflicting commit `onto` merged in… | `packages/agent-factory/src/wave/wave-fixes.ts:235-239` |

<a id="interface-openConflict"></a>

**`openConflict`** · `packages/agent-factory/src/wave/wave-fixes.ts:158-161` · function · ×5 files · ×6 uses

```ts
export function openConflict(fold: WaveFold, states: TaskStates): WaveConflict | null
```

The conflict whose task is neither done nor cancelled; null: none.

<a id="interface-ProtectedConflictError"></a>

**`ProtectedConflictError`** · `packages/agent-factory/src/wave/wave-fixes.ts:29-33` · class · ×4 files · ×6 uses

```ts
export class ProtectedConflictError extends Error
```

A conflict no agent may resolve: the conflicting `files` are protected. The message says what to do by hand.

<a id="interface-conflictTask"></a>

**`conflictTask`** · `packages/agent-factory/src/wave/wave-fixes.ts:69-90` · function · ×2 files · ×3 uses

```ts
export async function conflictTask(fold: WaveFold, phase: WaveConflict["phase"], files: readonly string[], conflict?: SyncConflict, label = fold.target): Promise<{ key: string; events: NewWaveEvent[] } | null>
```

The events that make a conflict work of the wave: a `conflict` event (the central branch's tip `head`, the commit
`onto` that did not merge, the conflicting files of their merge, else `files`) and the task `conflict-<n>` that
resolves it, its request naming the files and the subjects of both sides' commits.
- Null once the wave had `CONFLICT_TASKS` of its review and merge: the conflict blocks it. Those of syncs do not count
- Null for a sync's conflict that the wave's own merge does not meet: an earlier release's stack commit holds what a
  predecessor landed, which only that merge knows, or the branch moved since
- Throws `ProtectedConflictError` when a conflicting file is protected

Parameters
----------
conflict : SyncConflict | undefined
    SyncConflict -> what a sync met
    undefined -> the target's tip
label : string
    What the request calls the branch the commit is of.

<a id="interface-undoConflictBranch"></a>

**`undoConflictBranch`** · `packages/agent-factory/src/wave/wave-fixes.ts:226-228` · function · ×2 files · ×2 uses

```ts
export async function undoConflictBranch(fold: WaveFold, states: TaskStates): Promise<string | null>
```

`restoreConflictBranch` for a wave that rests afterwards: the detail of its block, null when nothing was to undo.

<a id="interface-PlanConflict"></a>

**`PlanConflict`** · `packages/agent-factory/src/wave/wave-fixes.ts:93` · type · ×1 files · ×1 uses

```ts
export type PlanConflict
```

A plan's conflict with its target as a wave is declared with it (`WaveInput.conflict`), and what its first task's coder reads.

<a id="interface-REVIEWER_FIX_CAP"></a>

**`REVIEWER_FIX_CAP`** · `packages/agent-factory/src/wave/wave-fixes.ts:242` · constant · ×1 files · ×1 uses

```ts
export const REVIEWER_FIX_CAP
```

How many `fix:` tasks the factory adds from a wave's fit findings; past it the wave blocks, `rejected`.

<a id="interface-cancelledConflictDetail"></a>

**`cancelledConflictDetail`** · `packages/agent-factory/src/wave/wave-fixes.ts:172-178` · function · ×1 files · ×1 uses

```ts
export async function cancelledConflictDetail(fold: WaveFold, states: TaskStates, events: readonly WaveEvent[]): Promise<string | null>
```

Why a wave that is to be reviewed blocks instead: a conflict's task was cancelled and the central branch lacks its
commit. Null when none was, or when the wave blocked on a conflict since: `waves.retry` then tries it again.

<a id="interface-configConflictText"></a>

**`configConflictText`** · `packages/agent-factory/src/wave/wave-fixes.ts:42-50` · function · ×1 files · ×1 uses

```ts
export async function configConflictText(repo: string, { kept, other, mergeBase }: { kept: ConfigSide; other: ConfigSide; mergeBase: string }): Promise<string>
```

What a fix task's request says about a `factory.yaml` in conflict: the version its worktree holds (`kept`) and where the others are.

<a id="interface-conflictStart"></a>

**`conflictStart`** · `packages/agent-factory/src/wave/wave-fixes.ts:184-188` · function · ×1 files · ×1 uses

```ts
export async function conflictStart(fold: WaveFold, conflict: WaveConflict): Promise<Pick<LaunchInput, "base" | "baseSha" | "mergesIn">>
```

How the task of a conflict starts (`LaunchInput`); one of an earlier release moves the central branch first.

<a id="interface-planConflict"></a>

**`planConflict`** · `packages/agent-factory/src/wave/wave-fixes.ts:100-110` · function · ×1 files · ×1 uses

```ts
export async function planConflict({ repo, branch, target }: CentralBranch, { from, commit: onto }: SyncConflict): Promise<PlanConflict | null>
```

The conflict of a plan's central branch, as it is now, with the commit `onto` of its target.
- Null when they do not conflict any more
- Throws `ProtectedConflictError` when a conflicting file is protected

<a id="interface-restoreConflictBranch"></a>

**`restoreConflictBranch`** · `packages/agent-factory/src/wave/wave-fixes.ts:209-223` · function · ×1 files · ×1 uses

```ts
export async function restoreConflictBranch(fold: WaveFold, states: TaskStates): Promise<{ isBack: boolean; detail: string } | null>
```

For a conflict of an earlier release: the latest conflict's task was cancelled or removed while the wave's central branch sits on the target's tip `conflictBranch`
moved it to: the central branch goes back to the tip the conflict recorded (`update-ref` from that tip only), so no review
sees an empty diff and records `merged` without the wave's change. Null when nothing is to undo, else whether the
branch is back (not while a worktree has it checked out) and the detail that says so.

<a id="interface-reviewerFixEvents"></a>

**`reviewerFixEvents`** · `packages/agent-factory/src/wave/wave-fixes.ts:248-258` · function · ×1 files · ×1 uses

```ts
export function reviewerFixEvents(fold: WaveFold, fix: { title: string; request: string; model?: Tier }): { key: string; events: NewWaveEvent[] } | null
```

The events of a fit pass's `fix:` task: a pending task `fix-<n>` titled `fix: ...` (a `tasks` event
`by: "reviewer"`); null once the wave has its `REVIEWER_FIX_CAP` of them. `fold` is the wave under its log lock.

<a id="interface-markersCommit"></a>

**`markersCommit`** · `packages/agent-factory/src/wave/wave-fixes.ts:235-239` · function · ×0 files · ×0 uses

```ts
export async function markersCommit(fold: WaveFold, conflict: WaveConflict): Promise<string>
```

The commit a conflict task's branch starts on: the central branch's `head` with the conflicting commit `onto` merged in
and the conflict markers left; for a conflict of an earlier release `onto` with `head` merged in. Its one parent is the
side merged into.
