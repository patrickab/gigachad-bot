# `packages/agent-factory/src/wave/wave-fixes.ts`

Builds the repair tasks the factory adds by itself: for merge conflicts and for the final reviewer's findings

When a wave (a group of coding tasks sharing one branch) conflicts with its target, or its final review rejects it, the wave goes back to building with one more task instead of stopping. For a conflict this file also moves the wave's branch so the repair can land on it, and moves it back when the repair is cancelled.

Consumes:
- The wave's branch and target tips in git, and their merge computed without a worktree
- The wave's log fold: earlier conflicts, fix count and existing task keys

Provides:
- The events that add a conflict task or a reviewer fix task, or nothing once the wave's limit is used up
- The branch move for a conflict task and its undo
- The starting commit of a conflict task: the wave's change on the target's tip with conflict markers left in
- Capped commit-subject lists for requests, also used for the plan landing's fix and for target-sync messages

Invariants:
- A branch is moved only from the exact tip the conflict recorded: the move for the task fails on any other tip but the target tip it moves to, the undo leaves any other tip as it is
- A branch checked out in a worktree is never moved
- After a cancelled conflict task the branch must return to the wave's own commits: otherwise a review sees an empty diff and records a merge without the change

Facts:
- The conflict and the starting commit must be computed from the merge base the review and merge use: that commit sits on the target alone, so a predecessor's leftovers in it would land as the wave's own change
- A file one side deleted carries no conflict markers, so the task's request lists those files separately
- Reviewer fix tasks are capped at 3 per wave and run on the small model tier unless one is given; the conflict cap lives with the task states
- wave-cancel.ts matches the words "checked out" in the undo's text to detect a failure

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commitSubjects`](#interface-commitSubjects) | function | ×2 | ×3 | The subjects of `base..tip`'s commits on `files` as bullets, at most `SUBJECTS_SHOWN`. | `packages/agent-factory/src/wave/wave-fixes.ts:109-114` |
| [`undoConflictBranch`](#interface-undoConflictBranch) | function | ×2 | ×2 | The latest conflict's task was cancelled or removed while the wave's branch sits on the target's tip `conflictBranch`… | `packages/agent-factory/src/wave/wave-fixes.ts:81-95` |
| [`REVIEWER_FIX_CAP`](#interface-REVIEWER_FIX_CAP) | constant | ×1 | ×1 | How many `fix:` tasks the factory adds from a wave's fit findings; past it the wave blocks, `rejected`. | `packages/agent-factory/src/wave/wave-fixes.ts:117` |
| [`conflictBranch`](#interface-conflictBranch) | function | ×1 | ×1 | Puts the wave's branch on the target's tip the conflict recorded (from the tip it recorded; there already: nothing), so… | `packages/agent-factory/src/wave/wave-fixes.ts:66-73` |
| [`conflictTask`](#interface-conflictTask) | function | ×1 | ×1 | The events that send a wave back to building when bringing its target in (`integrateTarget`) conflicted: a `conflict`… | `packages/agent-factory/src/wave/wave-fixes.ts:25-60` |
| [`markersCommit`](#interface-markersCommit) | function | ×1 | ×1 | The commit a conflict task's branch starts on: the wave's change (`head`) merged onto the target's tip `onto` with the… | `packages/agent-factory/src/wave/wave-fixes.ts:101-106` |
| [`reviewerFixEvents`](#interface-reviewerFixEvents) | function | ×1 | ×1 | The events of a fit pass's `fix:` task: a pending task `fix-&lt;n>` titled `fix: ...` (a `tasks` event `by: "reviewer"`);… | `packages/agent-factory/src/wave/wave-fixes.ts:123-133` |

<a id="interface-commitSubjects"></a>

**`commitSubjects`** · `packages/agent-factory/src/wave/wave-fixes.ts:109-114` · function · ×2 files · ×3 uses

```ts
export async function commitSubjects(repo: string, base: string, tip: string, files: readonly string[]): Promise<string>
```

The subjects of `base..tip`'s commits on `files` as bullets, at most `SUBJECTS_SHOWN`.

<a id="interface-undoConflictBranch"></a>

**`undoConflictBranch`** · `packages/agent-factory/src/wave/wave-fixes.ts:81-95` · function · ×2 files · ×2 uses

```ts
export async function undoConflictBranch(fold: WaveFold, states: TaskStates): Promise<string | null>
```

The latest conflict's task was cancelled or removed while the wave's branch sits on the target's tip `conflictBranch`
moved it to: the branch goes back to the tip the conflict recorded (`update-ref` from that tip only), so no review
sees an empty diff and records `merged` without the wave's change. The detail of the block, or null when nothing
is to undo.

<a id="interface-REVIEWER_FIX_CAP"></a>

**`REVIEWER_FIX_CAP`** · `packages/agent-factory/src/wave/wave-fixes.ts:117` · constant · ×1 files · ×1 uses

```ts
export const REVIEWER_FIX_CAP
```

How many `fix:` tasks the factory adds from a wave's fit findings; past it the wave blocks, `rejected`.

<a id="interface-conflictBranch"></a>

**`conflictBranch`** · `packages/agent-factory/src/wave/wave-fixes.ts:66-73` · function · ×1 files · ×1 uses

```ts
export async function conflictBranch(fold: WaveFold, conflict: WaveConflict): Promise<void>
```

Puts the wave's branch on the target's tip the conflict recorded (from the tip it recorded; there already: nothing),
so its conflict task's commit lands on it. Any other tip, or the branch checked out somewhere: `failed`.

<a id="interface-conflictTask"></a>

**`conflictTask`** · `packages/agent-factory/src/wave/wave-fixes.ts:25-60` · function · ×1 files · ×1 uses

```ts
export async function conflictTask(fold: WaveFold, phase: "review" | "merge", rebaseFiles: readonly string[]): Promise<{ key: string; events: NewWaveEvent[] } | null>
```

The events that send a wave back to building when bringing its target in (`integrateTarget`) conflicted: a
`conflict` event (the branch's tip `head`, the target's tip `onto`, the conflicting files of their merge, else
`rebaseFiles`) and the task `conflict-<n>` that resolves it, its request naming the files and the subjects of both
sides' commits. Null once the wave had `CONFLICT_TASKS`: the conflict blocks it.

<a id="interface-markersCommit"></a>

**`markersCommit`** · `packages/agent-factory/src/wave/wave-fixes.ts:101-106` · function · ×1 files · ×1 uses

```ts
export async function markersCommit(fold: WaveFold, conflict: WaveConflict): Promise<string>
```

The commit a conflict task's branch starts on: the wave's change (`head`) merged onto the target's tip `onto` with the
conflict markers left, one parent `onto`. Made in the repository, so no folder is needed.

<a id="interface-reviewerFixEvents"></a>

**`reviewerFixEvents`** · `packages/agent-factory/src/wave/wave-fixes.ts:123-133` · function · ×1 files · ×1 uses

```ts
export function reviewerFixEvents(fold: WaveFold, fix: { title: string; request: string; model?: Tier }): { key: string; events: NewWaveEvent[] } | null
```

The events of a fit pass's `fix:` task: a pending task `fix-<n>` titled `fix: ...` (a `tasks` event
`by: "reviewer"`); null once the wave has its `REVIEWER_FIX_CAP` of them. `fold` is the wave under its log lock.
